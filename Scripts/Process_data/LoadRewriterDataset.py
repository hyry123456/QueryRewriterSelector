#只训练查询改写
import os

import numpy as np
import torch
import torch.distributed as dist
from torch.optim import AdamW
from Scripts.Libs.MyImproveArguments import load_arguments, load_grpo_arguments, \
    load_eval_arguments, load_train_arguments
from Scripts.Libs.GRPO_Colpail_Lib import GRPO_Colpail, query_format_reward, RetrieveReward
from Scripts.Libs.Tools import Jsonl_Saver, check_gpu_architecture, save_qwen_lora, gather_retrieve
from Scripts.Libs.Train_Libs import extract_query, extract_query_info, extract_info


from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, BitsAndBytesConfig, AutoModel
from peft import LoraConfig, get_peft_model, PeftModel
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.nn.functional as F
from transformers.utils.import_utils import is_flash_attn_2_available
import torch.multiprocessing as mp
from transformers import get_linear_schedule_with_warmup
from Scripts.Libs.Tools import PartitionSampler, gather_objects, encode
from colpali_engine.models import ColPali, ColPaliProcessor
from Scripts.Libs.colpail_tools import colpail_tools, eval_images_collator, colpail_encode_processed
import pandas as pd
from datasets import Dataset


def check_index(line, target_ids, is_error):
    """检查实际编号，也就是分数，只要排名越前，分数越高"""
    if is_error:
        return 0
    min_index = len(line)
    if target_ids in line:
        index = np.where(line == target_ids)[0][0]
        min_index = min(min_index, index)
    return 1 - (min_index / len(line))

def main(rank, world_size, args, work_devices):
    # 初始化分布式进程
    dist.init_process_group(
        backend='gloo',
        init_method='tcp://127.0.0.1:23456',
        rank=rank,
        world_size=world_size
    )
    #注意rank和device的区别，device是运行设备，rank是对应线程编号
    device = work_devices[rank]
    print(device)

    torch.cuda.set_device(device)

    if args.extractor == "extract_info":
        rewards = [RetrieveReward(rank, args.use_ori_query), query_format_reward]
    elif args.extractor == "extract_query":
        rewards = [RetrieveReward(rank, args.use_ori_query), query_format_reward]

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,  # 启用4位加载
        bnb_4bit_quant_type="nf4",  # 量化类型（NF4/FP4）
        bnb_4bit_compute_dtype=torch.bfloat16,  # 计算精度
        bnb_4bit_use_double_quant=False
    )

    """这个阶段只使用lora的版本"""
    ref_model = AutoModelForCausalLM.from_pretrained(args.train_model_name,
                                                     quantization_config=quantization_config,
                                                     attn_implementation="flash_attention_2" if
                                                     is_flash_attn_2_available() and check_gpu_architecture() else None,
                                                     # attn_implementation="flash_attention_2",
                                                     torch_dtype=torch.bfloat16).to(device)
    ref_model.eval()
    model = PeftModel.from_pretrained(
        ref_model,
        "out_models/GRPO_Coss-1.7B-Colpali-combine-2/global_step_64/grpo_model_format",
        is_trainable=True  # 显式启用训练模式
    )

    model_name = "models/Colpail-base/lora"
    rag_model = ColPali.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map=f"cuda:{rank}",  # or "mps" if on Apple Silicon
    ).eval()
    rag_processor = ColPaliProcessor.from_pretrained(model_name)
    ctool = colpail_tools(rag_processor)

    grpo = GRPO_Colpail(rewards, args, device, rank)

    train_dl = grpo.prepare_dataloader(rank, world_size, args.eval_batch_size, train_ratio=0.03)
    # train_dl = grpo.prepare_dataloader(rank, world_size, args.eval_batch_size, train_ratio=0.6)

    if rank == 0:
        pbar = tqdm(total=len(train_dl), desc="Training", dynamic_ncols=True)
        print(f"输出路径为  {args.out_path} 每次{args.accumulation_steps}个问题， 生成 {args.num_generations}个")
    else:
        pbar = None

    if args.extractor == "extract_info":
        extractor = extract_info
    elif args.extractor == "extract_query_info":
        extractor = extract_query_info
    elif args.extractor == "extract_query":
        extractor = extract_query

    final_dataset = []
    print(f"rank {rank} step {len(train_dl)}")
    for batch_idx, batchs in enumerate(train_dl):
        #首先进行生成，让模型生成多种信息
        error_sum = torch.zeros(1, dtype=torch.int32)
        inputs, ori_queries, corpus_ids = batchs
        with torch.no_grad():
            ref_model.to(device)
            model.to(device)
            tem_inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model.base_model.generate(**tem_inputs, generation_config=grpo.train_generation_config)
            query_len = inputs["input_ids"].shape[1]  # 这个其实就是词数量，因为我们每一轮数据都是一个
            outputs.to("cpu")

        # 生成结束后，进行解码，得到生成的信息
        extract_dicts, queries, responses, errors = [], [], [], []
        for index in range(outputs.shape[0]):
            response = grpo.tokenizer.decode(outputs[index, query_len - 2:])  # 保证包含<think>标签
            responses.append(response)
            #提取提取问题来进行检索，加快速度，其他格式评估会经过上面的responses进行评估
            new_query, is_error, extract_dict = extractor(response, ori_queries[index // args.num_generations])
            extract_dicts.append(extract_dict)
            errors.append(is_error)
            if is_error:
                error_sum += 1
            if index % args.num_generations == 0:
                # queries.append(grpo_coss.INSTRUCTION + ori_queries[index // args.num_generations])   #额外计算初始情况
                queries.append(ori_queries[index // args.num_generations])   #额外计算初始情况
            queries.append(new_query)
        dist.all_reduce(error_sum, op=dist.ReduceOp.SUM)    #统计总错误率
        query_len = args.num_generations + 1  # 每一批共有梯度累计个新查询以及一个原查询
        for index, batch in enumerate(zip(ori_queries, corpus_ids)):
            ori_query, target_id = batch
            query_arr = queries[index * query_len: (index + 1) * query_len]
            final_dataset.append(
                {
                    "all_query": query_arr,
                    "target_id": target_id[0]
                }
            )




        # # 计算相似度，不需要梯度传播，所以直接使用评估加nograd
        # rag_model.to(device)
        # ref_model.to("cpu")
        # model.to("cpu")
        # all_indices = []
        # torch.cuda.empty_cache()
        # dist.barrier()
        # with torch.no_grad():  #进行相关性计算
        #     query_len = args.num_generations + 1   #每一批共有梯度累计个新查询以及一个原查询
        #     queries_embs = []
        #     for index, line_ids in enumerate(corpus_ids):
        #         if rank == 0:
        #             postfix = {"load_query_indices": index, "count": len(corpus_ids),
        #                                 "error sum": error_sum.item()}
        #             pbar.set_postfix(postfix)
        #         #首先编码全部的图片,每个设备都有一个重复的queries,在grpo阶段，不需要跨设备负样本，单设备即可,images_line是这个问题的所有图片
        #         with torch.no_grad():
        #             query_arr = queries[index * query_len: (index + 1) * query_len]
        #
        #             all_batch = rag_processor.process_queries(query_arr)
        #             queries_emb = colpail_encode_processed(all_batch, rag_model, pbar=None,
        #                                                    batch_size=16).to("cpu")
        #             queries_embs.append(queries_emb)
        #     scores_arr = ctool.get_relate_scores(queries_embs, args.emb_dir, device, pbar=pbar)
        #     for scores in scores_arr:
        #         values, indices = scores.topk(args.top_k, dim=1)  # 先固定检索概率
        #         all_indices.append(indices)
        #
        # rag_model.to("cpu")
        # ref_model.to(device)
        # model.to(device)
        #
        # # print(f"rank {rank} all index {all_indices}")
        # # for outputs, logits_to_keep in arr_outputs:
        # for index in range(len(all_indices)):
        #     torch.cuda.empty_cache()
        #     step_response = responses[index * args.num_generations: (index + 1) * args.num_generations]
        #     step_outputs = outputs[index * args.num_generations: (index + 1) * args.num_generations]
        #     step_error = errors[index * args.num_generations: (index + 1) * args.num_generations]
        #     tem = []
        #     for i in range(step_outputs.shape[0]):
        #         tem.append(grpo.tokenizer.decode(step_outputs[i, :]))
        #
        #     indices = all_indices[index]
        #     ori_query = ori_queries[index]
        #     query_arr = queries[index * query_len: (index + 1) * query_len]
        #     reward_kwargs = {"step_response": step_response, "indices": indices, "target_ids": corpus_ids[index],
        #                      "ori_query": ori_query, "errors": step_error, "is_log": False}
        #
        #     # values = rewards[0](**reward_kwargs)
        #     scores = [check_index(indices[0], corpus_ids[index][0], False)]
        #

        if rank == 0:
            pbar.update(1)
    final_dataset = gather_objects(final_dataset)
    if rank == 0:
        rewrite_df = pd.DataFrame(final_dataset)
        rewrite_dataset = Dataset.from_pandas(rewrite_df)
        rewrite_dataset.save_to_disk(args.out_path)
        print(rewrite_dataset)
    else:
        final_dataset = None
    dist.destroy_process_group()


if __name__ == '__main__':
    args = load_arguments([load_grpo_arguments, load_eval_arguments, load_train_arguments])

    # 确保 `mp.spawn` 在 `__main__` 保护下运行
    # world_size = 1
    # work_devices = [0]
    # world_size = 2
    # work_devices = [0, 1]
    world_size = 3
    work_devices = [0, 1, 2]
    # world_size = 4
    # work_devices = [0, 1, 2, 3]
    # try:
    # mp.spawn(main, args=(world_size, args, work_devices), nprocs=world_size, join=True)
    main(0, 1, args, [0])
    # except Exceptiwwon as e:
    # # 捕获异常并打印错误
    #     print(e)