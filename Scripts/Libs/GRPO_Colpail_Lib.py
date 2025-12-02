from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, QuantoConfig
from typing import Any, Union
import torch
from torch.nn import CrossEntropyLoss
from datasets import load_from_disk
from torch.utils.data import DataLoader, DistributedSampler
import torch.distributed as dist
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F
import random
import re
from Scripts.Libs.Tools import gather_objects, PartitionSampler
import faiss
import time, math
from Scripts.Libs.Tools import gather_retrieve
from Scripts.Libs.Tools import encode
from Scripts.Libs.colpail_tools import colpail_tools, eval_images_collator, colpail_encode_processed


def selective_log_softmax(logits, index):
    """
    A memory-efficient implementation of the common `log_softmax -> gather` operation.

    This function is equivalent to the following naive implementation:
    ```python
    logps = torch.gather(logits.log_softmax(-1), dim=-1, index=index.unsqueeze(-1)).squeeze(-1)
    ```

    Args:
        logits (`torch.Tensor`):
            Logits tensor of shape `(..., num_classes)`.
        index (`torch.Tensor`):
            Index tensor of shape `(...)`, specifying the positions to gather from the log-softmax output.

    Returns:
        `torch.Tensor`:
            Gathered log probabilities with the same shape as `index`.
    """
    if logits.dtype in [torch.float32, torch.float64]:
        selected_logits = torch.gather(logits, dim=-1, index=index.unsqueeze(-1)).squeeze(-1)
        # loop to reduce peak mem consumption
        logsumexp_values = torch.stack([torch.logsumexp(lg, dim=-1) for lg in logits])
        per_token_logps = selected_logits - logsumexp_values  # log_softmax(x_i) = x_i - logsumexp(x)
    else:
        # logsumexp approach is unstable with bfloat16, fall back to slightly less efficent approach
        per_token_logps = []
        for row_logits, row_labels in zip(logits, index):  # loop to reduce peak mem consumption
            row_logps = F.log_softmax(row_logits, dim=-1)
            row_per_token_logps = row_logps.gather(dim=-1, index=row_labels.unsqueeze(-1)).squeeze(-1)
            per_token_logps.append(row_per_token_logps)
        per_token_logps = torch.stack(per_token_logps)
    return per_token_logps


def extract_format(text, format_arr):
    flags = re.DOTALL  # so dot matches newlines
    out = {}
    #"think", "query", "info"
    for tag in format_arr:
        m = re.search(fr"<{tag}>(.*?)</{tag}>", text, flags)
        if m:
            out[tag] = m.group(1).strip()
        else:
            out[tag] = None
    return out


class RetrieveReward:
    def __init__(self, rank, use_ori_query):
        """根据标准化分数的变化来判断评分的质量"""
        self.rank = rank
        self.use_ori_query = use_ori_query

    def check_index(self, line, target_ids, error):
        """检查实际编号，也就是分数，只要排名越前，分数越高"""
        if error:
            return 0
        min_index = len(line)
        for i in target_ids:
            if i in line:
                index = np.where(line == i)[0][0]
                min_index = min(min_index, index)
        return 1 - (min_index / len(line))


    def __call__(self, target_ids, indices, errors, **kwargs):
        """Reward function that checks if the completion is the same as the ground truth."""
        rewards = []
        # ori_score = math.log(1 + self.check_index(indices[0], target_ids, False))
        ori_score = self.check_index(indices[0], target_ids, False)
        for id in range(indices.shape[0] - 1):
            # score = math.log(1 + self.check_index(indices[id + 1], target_ids, errors[id]))
            score = self.check_index(indices[id + 1], target_ids, errors[id])
            if self.use_ori_query:
                rewards.append(score - ori_score)  #为了避免分数崩溃，加一个极小值。
            else:
                rewards.append(score)
        return rewards


def info_format_reward(step_response, **kwargs):
    """用来提取格式，判断是否有think和info"""
    reward = []
    flags = re.DOTALL  # so dot matches newlines
    for response in step_response:
        extract_dict = extract_format(response, ["think", "info"])
        score = sum(1 for v in extract_dict.values() if v is not None)
        score1 = 0
        if extract_dict["think"] is not None and extract_dict["info"] is not None:
            tem1 = re.search(fr"</think>(.*?)<info>", response, flags) #有可能格式会反过来，直接不给分
            if tem1 is not None:
                m1 = tem1.group(1)
                m1_len = min(100, max(3, len(m1)))
                score1 = 1.0 - (m1_len - 3) / (100 - 3) #用线性插值来计算分数
        reward.append((score / 2.0 + score1) / 2)
    return reward


def query_format_reward(step_response, **kwargs):
    """用来提取格式，判断是否有think和info"""
    reward = []
    flags = re.DOTALL  # so dot matches newlines
    for response in step_response:
        extract_dict = extract_format(response, ["think", "query"])
        score = sum(1 for v in extract_dict.values() if v is not None)
        score1 = 0
        if extract_dict["think"] is not None and extract_dict["query"] is not None:
            tem1 = re.search(fr"</think>(.*?)<query>", response, flags) #有可能格式会反过来，直接不给分
            if tem1 is not None:
                m1 = tem1.group(1)
                m1_len = min(100, max(3, len(m1)))
                score1 = 1.0 - (m1_len - 3) / (100 - 3) #用线性插值来计算分数
        reward.append((score / 2.0 + score1) / 2)

    return reward




class GRPO_Colpail:
    """这个代码改错了，之后补充"""
    def __init__(self, reward_funcs, args, device, rank):
        #大致框架搭建完成，之后试一下将ref模型也放在device0,这样避免每一个设备都加载一个ref，时在是没空间了
        self.reward_funcs = reward_funcs
        self.num_generations = args.num_generations
        self.beta = args.beta
        self.device = device
        self.rank = rank
        self.train_dataset_path = args.train_dataset_path
        self.test_dataset_path = args.test_dataset_path
        self.system_prompt = args.system_prompt
        self.eval_ds_ratio = args.eval_ds_ratio
        self.accumulation_steps = args.accumulation_steps
        self.eval_batch_size = args.eval_batch_size
        self.eval_gen_count = 2

        #加载编码器
        self.tokenizer = AutoTokenizer.from_pretrained(args.train_model_name, padding_side="left")
        self.train_generation_config = GenerationConfig.from_pretrained(args.train_model_name)
        self.eval_generation_config = GenerationConfig.from_pretrained(args.train_model_name)

        #提升生成的随机性
        self.train_generation_config.temperature = 1.0  # 增加随机性
        self.train_generation_config.top_p = 0.9  # 动态选择候选词范围
        self.train_generation_config.top_k = 200  # 扩大候选词池
        self.train_generation_config.num_beams = 1  # 禁用束搜索
        self.train_generation_config.repetition_penalty = 1  # 减弱重复抑制
        self.train_generation_config.do_sample = True  # 启用采样模式
        self.train_generation_config.no_repeat_ngram_size = 0  # 禁用n-gram重复抑制

        #初始化训练数据集
        self.eval_images_ds = None
        self.train_images_ds = None
        self.eval_images_dl = None
        self.eval_dl = None

        dist.barrier()

        # Reward weights
        if args.reward_weights is not None:
            if len(args.reward_weights) != len(reward_funcs):
                raise ValueError(
                    f"Number of reward weights ({len(args.reward_weights)}) must match number of reward "
                    f"functions ({len(reward_funcs)})"
                )
            self.reward_weights = torch.tensor(args.reward_weights, dtype=torch.bfloat16, device=self.device)
        else:
            self.reward_weights = torch.ones(len(reward_funcs), dtype=torch.bfloat16, device=self.device)

    def data_collator(self, features):
        """因为Coss时候只能使用余项相似度来打分，因此处理有点区别"""
        prompts, queries, corpus_ids = [], [], []

        # 首先根据问题以及提示训练input
        for feature in features:
            prompt = [{"role": "system", "content": self.system_prompt}]
            prompt.append({"role": "user", "content": "Query: " + feature["question"]})
            prompts.extend([prompt] * self.num_generations)
            queries.append(feature["question"])
            corpus_ids.append([feature["image_id"]])

        # print(queries)

        system_user_chat = self.tokenizer.apply_chat_template(
            prompts,
            continue_final_message=False,
            tokenize=False,
            add_generation_prompt=True,
        )   #只有询问
        #因为apply_chat_template有bos和eos，所以我们不需要设置，且因为pad也为eos，可以让模型学会生成eos
        batch = self.tokenizer(system_user_chat, padding=True, truncation=True, return_tensors="pt",
                               add_special_tokens=False, max_length=240)

        for i in range(batch["input_ids"].shape[0]):
            tem = self.tokenizer.decode(batch["input_ids"][i])

        # 新增检查逻辑
        input_ids = batch["input_ids"]
        vocab_size = len(self.tokenizer.vocab)


        # 断言所有token ID在合理范围内（0 <= id < vocab_size）
        assert torch.all(input_ids >= 0), f"存在负数token ID：{input_ids[input_ids < 0]}"
        assert torch.all(
            input_ids < vocab_size), f"存在超出词汇表({vocab_size})的ID：{input_ids[input_ids >= vocab_size]}"

        return (batch, queries, corpus_ids)

    def eval_data_collator(self, features):
        """因为Coss时候只能使用余项相似度来打分，因此处理有点区别"""
        prompts, queries, corpus_ids = [], [], []

        # 首先根据问题以及提示训练input
        for feature in features:
            prompt = [{"role": "system", "content": self.system_prompt}]
            prompt.append({"role": "user", "content": "Query: " + feature["question"]})
            prompts.extend([prompt] * self.eval_gen_count)     #进行拓展评估
            queries.append(feature["question"])
            corpus_ids.append([feature["image_id"]])

        system_user_chat = self.tokenizer.apply_chat_template(
            prompts,
            continue_final_message=False,
            tokenize=False,
            add_generation_prompt=True,
        )   #只有询问
        #因为apply_chat_template有bos和eos，所以我们不需要设置，且因为pad也为eos，可以让模型学会生成eos
        batch = self.tokenizer(system_user_chat, padding=True, truncation=True, return_tensors="pt",
                               add_special_tokens=False, max_length=240)

        # 新增检查逻辑
        input_ids = batch["input_ids"]
        vocab_size = len(self.tokenizer.vocab)


        # 断言所有token ID在合理范围内（0 <= id < vocab_size）
        assert torch.all(input_ids >= 0), f"存在负数token ID：{input_ids[input_ids < 0]}"
        assert torch.all(
            input_ids < vocab_size), f"存在超出词汇表({vocab_size})的ID：{input_ids[input_ids >= vocab_size]}"

        return (batch, queries, corpus_ids)


    def prepare_dataloader(self, rank, world_size, batch_size=8, train_ratio=1.0):
        """处理数据集的代码，因为在评估时需要对所有图片进行编码后评估，因此需要准备三个数据"""
        train_dl = load_from_disk(self.train_dataset_path)
        eval_dl = load_from_disk(self.test_dataset_path)

        split_dataset = eval_dl.train_test_split(
            test_size=self.eval_ds_ratio,
            seed=42  # 固定随机种子
        )
        eval_query_dl = split_dataset["test"]

        if train_ratio != 1.0:
            split_dataset = train_dl.train_test_split(
                test_size=train_ratio,
                seed=42  # 固定随机种子
            )
            train_dl = split_dataset["test"]

        train_query_dl = train_dl

        train_collator = self.data_collator
        eval_collator = self.eval_data_collator

        # 验证集采样器（分布式+不shuffle）
        eval_sampler = DistributedSampler(
            eval_query_dl,
            num_replicas=world_size,
            rank=rank,
            shuffle=False  # 验证集不需要shuffle
        )

        # 验证集采样器（分布式+不shuffle）
        train_sampler = DistributedSampler(
            train_query_dl,
            num_replicas=world_size,
            rank=rank,
            shuffle=True  # 验证集不需要shuffle
        )

        # 创建训练数据加载器
        train_dataloader = DataLoader(
            train_query_dl,
            batch_size=self.accumulation_steps,  #为了加快速度，将梯度累积的所有批在同一时刻生成
            sampler=train_sampler,
            num_workers=0,
            pin_memory=True,
            collate_fn=train_collator,
            # shuffle=True  # 验证集不需要shuffle
        )

        # 创建验证数据加载器
        self.eval_dl = DataLoader(
            eval_query_dl,
            batch_size=batch_size,
            sampler=eval_sampler,
            num_workers=0,  #全部都只能设置为0,避免同时打开太多文件
            pin_memory=True,
            collate_fn=eval_collator
        )

        return train_dataloader


    """准备输入数据 """
    def prepare_inputs(self, outputs, step_mask, logit_to_keep,
                       ref_model, reward_kwargs) -> dict[str, Union[torch.Tensor, Any]]:
        world_size = dist.get_world_size()
        with torch.no_grad():
            rewards_per_func = torch.zeros(outputs.shape[0], len(self.reward_funcs), device=self.device)
            for i, reward_func in enumerate(self.reward_funcs):
                # reward_kwargs = {"indices": indexes, "responses": response, "target_id": target_id}
                output_reward_func = reward_func(**reward_kwargs)  # 只指定两个主要参数，需要就另外获取
                rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=self.device)

            # 假设 all_rewards_per_func 是包含4个设备张量的列表，每个形状为 (len(response), len(self.reward_funcs))
            gathered_list = [torch.zeros_like(rewards_per_func) for _ in range(world_size)]
            dist.all_gather(gathered_list, rewards_per_func)
            combined_rewards = torch.cat(gathered_list, dim=0).mean(dim=0)
            # 计算本地数据列和 (shape [2])
            # local_sum = rewards_per_func.sum(dim=0)
            # 计算全局均值
            # global_mean = combined_rewards * self.reward_weights

            rewards = (rewards_per_func * self.reward_weights.unsqueeze(0)).sum(dim=1)

            # Compute grouped-wise rewards，计算每个组的平均值和方差
            mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
            std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)

            # Normalize the rewards to compute the advantages，将每个均值以及方差都拷贝生成数量次，用于每个分数的计算
            mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
            std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
            advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)  # 得到每个生成的标准化分数

            advantages_diff = torch.max(advantages) - torch.min(advantages)
            advantages_diff = advantages_diff.item()  #优势差，用来外部选择是否反向传播

            # advantages = spread_tensors(advantages, self.rank)    #分配出每个设备的对应优势分数
            attention_mask = torch.ones_like(outputs, device=outputs.device)
            attention_mask[:, :step_mask.shape[1]] = step_mask      #mask和初始mask一致，本质上就是只填充前面，不要官后面
            per_token_logs = self._get_per_token_logps(ref_model, outputs, attention_mask, logit_to_keep)
            # for i in range(outputs.shape[0]):
            #     tem = self.tokenizer.decode(outputs[i])
            mask_outputs = outputs[:, -logit_to_keep:]   #避免最初的eos的影响
            #测试舍去填充部分的损失

            is_eos = mask_outputs == self.tokenizer.eos_token_id
            eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=self.device)
            eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
            sequence_indices = torch.arange(is_eos.size(1), device=self.device).expand(is_eos.size(0), -1)
            completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()  # 遮蔽除了EOS后面的所有token，不遮蔽EOS

            # 计算每列最大值
            # max_values, _ = torch.max(combined_rewards, dim=0)
            data = (rewards_per_func * self.reward_weights).sum(dim=0)
            max_index = torch.argmax(data)
            max_values = rewards_per_func[max_index]
        return {
            "attention_mask": attention_mask,
            "outputs": outputs,
            "ref_per_token_logps": per_token_logs,
            "completion_mask": completion_mask,
            "logits_to_keep": logit_to_keep,
            "advantages": advantages,
            "global_mean": combined_rewards.to("cpu"),
            "max_reward": max_values.to("cpu"),
            "advantages_diff": advantages_diff,
        }

    # Get the per-token log probabilities for the completions for the model and the reference model
    def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep):
        # We add 1 to `logits_to_keep` because the last logits of the sequence is later excluded，logits_to_keep是从末尾开始的，所以保存了所有生成的logits
        logits = model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=logits_to_keep + 1).logits

        logits = logits[:, :-1, :]  # (B, L-1, V), exclude the last logit: it corresponds to the next token pred

        input_ids = input_ids[:, -logits_to_keep:]
        # For transformers<=4.48, logits_to_keep argument isn't supported, so here we drop logits ourselves.
        # See https://github.com/huggingface/trl/issues/2770
        logits = logits[:, -logits_to_keep:]
        return selective_log_softmax(logits, input_ids)  # compute logprobs for the input tokens

    def _grpo_kl(self, pi_logprob, pi_ref_logprob):
        ratio = torch.exp(pi_ref_logprob - pi_logprob)
        return ratio - 1 - (pi_ref_logprob - pi_logprob)

    def compute_loss(self, inputs, model):
        # Compute the per-token log probabilities for the model
        epsilon, group_num = 0.1, 1
        # input_ids, atten = inputs["inputs"]["input_ids"], inputs["inputs"]["attention_mask"]
        logits_to_keep = inputs["logits_to_keep"]
        completion_mask = inputs["completion_mask"]
        attention_mask = inputs["attention_mask"]

        torch.cuda.empty_cache()
        per_token_logps = self._get_per_token_logps(model, inputs["outputs"], attention_mask, logits_to_keep)
        ref_per_token_logps = inputs["ref_per_token_logps"]  # 参考输出的概率

        advantages = inputs["advantages"]

        # per_token_prob_old = torch.exp(per_token_logps.detach())    #这个错了，不应该加exsp，但是我发现拟合效果好像不错，先别改
        per_token_prob_old = per_token_logps.detach()    #这个才是对的
        kl = self._grpo_kl(per_token_logps, ref_per_token_logps)
        coef_1 = torch.exp(per_token_logps - per_token_prob_old)
        coef_2 = torch.clamp(coef_1, 1 - epsilon, 1 + epsilon)   #梯度限制
        advantage = advantages.unsqueeze(dim=1)  # [a, b ,c] -> [[a], [b], [c]]
        per_token_loss1 = coef_1 * advantage
        per_token_loss2 = coef_2 * advantage

        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
        per_token_loss = per_token_loss + self.beta * kl

        loss = ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()
        kl = kl.mean()
        dist.all_reduce(kl, op=dist.ReduceOp.SUM)
        kl = kl / dist.get_world_size()
        return loss, kl.item()

    @torch.no_grad()
    def evaluate(self, generate_model, ref_model, rag_model, rag_processor, extractor, ctool, emb_dir, pbar, xls_saver,
                 use_grpo=False):
        """进行能力评估，对于初始阶段，不需要grpo"""
        #首先调整模式，进入评估模式
        rag_model.to("cpu")
        generate_model.eval()
        #生成所有的问题，之所以一开始就这么做，因为这样不用反复切换设备
        error_sum, generate_len = torch.zeros(1, dtype=torch.int32), torch.zeros(1, dtype=torch.float32)
        final_query, target_ids, ori_query = [], [], []    #临时存储设备的所有数据，方便计算最终概率
        #开始遍历测试集合
        for index, batch in enumerate(self.eval_dl):
            inputs, ori_queries, targets = batch
            ori_query.extend(ori_queries)
            target_ids.extend(targets)
            if use_grpo:
                torch.cuda.empty_cache()
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    outputs = generate_model.generate(**inputs, generation_config=self.train_generation_config)
                    query_len = inputs["input_ids"].shape[1]
                    generate_len += outputs.shape[1] - query_len
                    #遍历提取出来的结果
                    for i in range(outputs.shape[0]):
                        full_response = self.tokenizer.decode(outputs[i, query_len - 2:])
                        # print(full_response)
                        new_query, is_error, _ = extractor(full_response, "")
                        if is_error:
                            error_sum += 1
                        final_query.append(new_query)

            if self.rank == 0:
                pbar.set_postfix({"generate info": index, "Total": len(self.eval_dl)})

        rag_model.to(self.device)
        ref_model.to("cpu")
        generate_model.to("cpu")

        sum_acc, sum_v, rewrite_acc = torch.zeros(1, dtype=torch.int32),torch.zeros(1, dtype=torch.int32),\
            torch.zeros(1, dtype=torch.int32)
        torch.cuda.empty_cache()
        emb_arr, target_arr = [], []
        # 由于有多个id，需要改变
        for i in range(0, len(ori_query), self.eval_batch_size):
            end = min(i + self.eval_batch_size, len(ori_query))
            queries, targets = ori_query[i: end], target_ids[i: end]
            all_batch = rag_processor.process_queries(queries)
            queries_emb = colpail_encode_processed(all_batch, rag_model, pbar=None,
                                                   batch_size=16).to("cpu")
            emb_arr.append(queries_emb)
            target_arr.append(targets)
            if self.rank == 0:
                pbar.set_postfix({"eval ori query": i // self.eval_batch_size, "Total": len(ori_query) // self.eval_batch_size})
        scores_arr = ctool.get_relate_scores(emb_arr, emb_dir, self.device)
        for scores, targets in zip(scores_arr, target_arr):
            values, indices = scores.topk(10, dim=1)  # 先固定检索概率
            for index_line, target_line in zip(indices, targets):
                for target in target_line:
                    if target in index_line:
                        sum_acc += 1
                        break
                sum_v += 1
            if self.rank == 0:
                pbar.set_postfix({"eval ori query emb": i // self.eval_batch_size, "Total": len(ori_query) // self.eval_batch_size})


        query_count = torch.tensor(len(final_query))
        dist.all_reduce(query_count, op=dist.ReduceOp.SUM)
        dist.all_reduce(sum_acc, op=dist.ReduceOp.SUM)
        dist.all_reduce(sum_v, op=dist.ReduceOp.SUM)
        dist.all_reduce(error_sum, op=dist.ReduceOp.SUM)
        format_error = error_sum.item() / float(query_count.item() * dist.get_world_size())
        acc = sum_acc.item() / float(sum_v.item())
        torch.cuda.empty_cache()

        generate_len = generate_len / len(self.eval_dl)
        dist.all_reduce(generate_len, op=dist.ReduceOp.SUM)
        generate_len = generate_len / dist.get_world_size()
        if self.rank == 0:
            print(f"原始准确度为{acc}")
            xls_saver.update("ori acc", acc)
        if use_grpo:
            emb_arr, target_arr = [], []
            for i in range(0, len(ori_query), self.eval_batch_size):
                beg, end = i * self.eval_gen_count, min(i + self.eval_batch_size, len(ori_query)) * self.eval_gen_count
                queries, targets = final_query[beg: end], target_ids[i:int(end / self.eval_gen_count)]

                all_batch = rag_processor.process_queries(queries)
                queries_emb = colpail_encode_processed(all_batch, rag_model, pbar=None,
                                                       batch_size=16).to("cpu")
                emb_arr.append(queries_emb)
                target_arr.append(targets)

                if self.rank == 0:
                    pbar.set_postfix({"eval final query": i // self.eval_batch_size, "Total": len(ori_query) // self.eval_batch_size})

            scores_arr = ctool.get_relate_scores(emb_arr, emb_dir, self.device)
            for scores, targets in zip(scores_arr, target_arr):
                values, indices = scores.topk(10, dim=1)  # 先固定检索概率
                for i, target_line in enumerate(targets):
                    num_indices = indices[i * self.eval_gen_count: (i + 1) * self.eval_gen_count].flatten()
                    for target in target_line:
                        if target in num_indices:
                            rewrite_acc += 1
                            break
                if self.rank == 0:
                    pbar.set_postfix({"eval final query emb": i // self.eval_batch_size, "Total": len(ori_query) // self.eval_batch_size})

            dist.all_reduce(rewrite_acc, op=dist.ReduceOp.SUM)  #对重写结果求和
            if self.rank == 0:
                rewrite_acc = rewrite_acc.item() / float(sum_v.item())
                xls_saver.update("format_error", format_error)
                xls_saver.update("rewriter acc", rewrite_acc)
                xls_saver.update("generate_len", generate_len.item())
                print(f"提升了{rewrite_acc - acc} 格式错误率{format_error}")
            acc = rewrite_acc
        rag_model.to("cpu")
        generate_model.train()
        return 1.0 - acc

