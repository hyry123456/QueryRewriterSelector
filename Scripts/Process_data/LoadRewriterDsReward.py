#统一评估数据集的代码
from Scripts.Libs.MyImproveArguments import load_arguments, evaluate_final
import os
import torch
import torch.distributed as dist
from Scripts.Libs.MyImproveArguments import load_arguments, load_grpo_arguments, \
    load_eval_arguments, load_train_arguments
from Scripts.Libs.Tools import Jsonl_Saver, check_gpu_architecture, faiss_tools_single, gather_retrieve
from Scripts.Libs.Train_Libs import extract_query, extract_query_info, extract_info


from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, BitsAndBytesConfig, BertTokenizer
from peft import LoraConfig, get_peft_model, PeftModel
from transformers.utils.import_utils import is_flash_attn_2_available
import torch.multiprocessing as mp
from datasets import load_from_disk
from torch.utils.data import DataLoader, DistributedSampler
from Scripts.Libs.colpail_tools import colpail_tools, eval_images_collator, colpail_encode_processed
from colpali_engine.models import ColPali
from Scripts.Libs.MyColpaliProcessor import ColPaliProcessor
from Scripts.Libs.RewardModel_Lib import RewardBert
import numpy as np
from Scripts.Libs.Tools import gather_objects
torch.set_float32_matmul_precision('high')
import pandas as pd
from datasets import Dataset

def data_collator(features):
    queries, target_ids = [], []
    for feature in features:
        tem_q = feature["ori_q"]
        tem_q.extend(feature["re_q"])
        queries.append(tem_q)
        target_ids.append(feature["target_id"])

    return queries, target_ids


def check_index(line, target_ids):
    """检查实际编号，也就是分数，只要排名越前，分数越高"""
    min_index = len(line)
    if target_ids in line:
        index = np.where(line == target_ids)[0][0]
        min_index = min(min_index, index)
    return 1 - (min_index / len(line))


def main(rank, world_size, work_devices):
    # 初始化分布式进程
    dist.init_process_group(
        backend='gloo',
        init_method='tcp://127.0.0.1:34567',
        rank=rank,
        world_size=world_size
    )
    # 注意rank和device的区别，device是运行设备，rank是对应线程编号
    device = work_devices[rank]
    print(device)

    torch.cuda.set_device(device)

    eval_ds = load_from_disk("processed_datas/Match/Qwen3-1.7B_zero_shot_ds")
    eval_sampler = DistributedSampler(
        eval_ds,
        num_replicas=world_size,
        rank=rank,
        shuffle=True  # 验证集不需要shuffle
    )
    # 创建验证数据加载器
    eval_dl = DataLoader(
        eval_ds,
        batch_size=128,
        num_workers=0,  # 全部都只能设置为0,避免同时打开太多文件
        pin_memory=True,
        collate_fn=data_collator,
        sampler=eval_sampler,
    )
    if rank == 0:
        pbar = tqdm(total=len(eval_dl), desc="Training", dynamic_ncols=True)
    else:
        pbar = None
    model_name = "models/Colpail-base/lora"
    rag_model = ColPali.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map=f"cuda:{device}",  # or "mps" if on Apple Silicon
    ).eval()
    rag_processor = ColPaliProcessor.from_pretrained(model_name)
    ctool = colpail_tools(rag_processor)

    final_dataset = []
    print(f"Datasets batch {len(eval_dl)}")
    for queries, target_ids in eval_dl:
        queries_embs, tem_q, offset_index = [], [], 0
        for query_batch in queries:
            tem_q.extend(query_batch)
        all_batch = rag_processor.process_queries(tem_q)
        queries_emb = colpail_encode_processed(all_batch, rag_model, pbar=pbar,
                                               batch_size=64).to("cpu")
        for query_batch in queries:
            embs = queries_emb[offset_index:offset_index + len(query_batch), :, :]
            queries_embs.append(embs)
            offset_index += len(query_batch)
            # with torch.no_grad():
            #     all_batch = rag_processor.process_queries(query_batch)
            #     queries_emb = colpail_encode_processed(all_batch, rag_model, pbar=pbar,
            #                                            batch_size=32).to("cpu")
            #     queries_embs.append(queries_emb)

        scores_arr = ctool.get_relate_scores(queries_embs, "processed_datas/Embeddings/colpail_final_combine_test",
                                             device, pbar=pbar)
        all_indices = []
        for scores in scores_arr:
            values, indices = scores.topk(1000, dim=1)  # 先固定检索概率
            all_indices.append(indices)

        for index in range(len(all_indices)):
            torch.cuda.empty_cache()
            # scores = [check_index(indices[0], target_ids[index])]
            ori_score = check_index(all_indices[index][0], target_ids[index][0])
            for i in range(len(queries[0]) - 1):
                # scores.append(check_index(indices[1 + i], target_ids[index], step_error[i]))
                re_score = check_index(all_indices[index][1 + i], target_ids[index][0])
                final_dataset.append({
                    "ori_query": queries[index][0],
                    "rewrite_query": queries[index][1 + i],
                    "ori_reward": ori_score,
                    "re_reward": re_score
                })
        if rank == 0:
            pbar.update()
    final_dataset = gather_objects(final_dataset)
    if rank == 0:
        rewrite_df = pd.DataFrame(final_dataset)
        rewrite_dataset = Dataset.from_pandas(rewrite_df)
        rewrite_dataset.save_to_disk("processed_datas/Match/Qwen3-1.7B_zero_shot_ds-reward")
        print(rewrite_dataset)
    else:
        final_dataset = None
    dist.destroy_process_group()

if __name__ == '__main__':
    world_size = 3
    work_devices = [0, 1, 2]
    world_size = 4
    work_devices = [0, 1, 2, 3]
    # try:
    # mp.spawn(main, args=(world_size, work_devices), nprocs=world_size, join=True)
    main(0, 1, [0])
    # except Exceptiwwon as e:
    # # 捕获异常并打印错误
    #     print(e)