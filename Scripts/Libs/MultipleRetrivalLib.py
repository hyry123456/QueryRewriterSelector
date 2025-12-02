from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, QuantoConfig
from typing import Any, Union
import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader, DistributedSampler
import torch.distributed as dist
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F
import re
import time, math
from Scripts.Libs.MultipleRetrievalTools import MultipleRetrivalTools, get_first_reward, get_second_reward, \
    select_better_need_retrieve, get_info_query_dict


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
    """多检索模式下只需要评估最终检索效果，不需要原查询"""
    def __init__(self, rank):
        """根据标准化分数的变化来判断评分的质量"""
        self.rank = rank

    def check_index(self, line, target_ids):
        """检查实际编号，也就是分数，只要排名越前，分数越高"""
        min_index = len(line)
        for i in target_ids:
            if i in line:
                index = np.where(line == i)[0][0]
                min_index = min(min_index, index)
        return 1 - (min_index / len(line))

    def __call__(self, target_ids, indices, errors, select_ids, **kwargs):
        """Reward function that checks if the completion is the same as the ground truth."""
        rewards = []
        # 这里没有完成，应该需要进行情况判断
        for id in range(indices.shape[0]):
            mask = ~np.isin(indices[id], select_ids[id])  # ~表示逻辑取反
            true_ind = indices[id][mask]
            if errors[id]:
                score = 0
            else:
                score = self.check_index(true_ind, target_ids)
            rewards.append(math.log(1 + score))
        return rewards


def info_format_reward(step_response, **kwargs):
    """用来提取格式，判断是否有think和info，也就是第二轮以及迭代"""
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
                score1 = 1.0 - (m1_len - 3) / (100 - 3)  # 用线性插值来计算分数
        reward.append((score / 2.0 + score1) / 2)
    return reward


def query_format_reward(step_response, **kwargs):
    """用来提取格式，判断是否有think和query"""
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


class MultipleRetrival:
    """这个代码改错了，之后补充"""
    def __init__(self, args, device, rank, corpus):
        #大致框架搭建完成，之后试一下将ref模型也放在device0,这样避免每一个设备都加载一个ref，时在是没空间了
        #首先固定奖励函数，因为格式定死了,就不传入了
        self.first_reward = [query_format_reward, RetrieveReward(rank)]
        #其实打分有一个问题，也就是为了避免重复检索，应该有一个筛选后再评估的机制，应该改再Retrieve中
        self.second_reward = [info_format_reward, RetrieveReward(rank)]   #理论上需要对总结进行评分，太麻烦了，后续再说
        self.retrieve_index = 1  #检索分数的编号，这里统一管理
        self.reward_weights = torch.tensor([1.0, 5.0], dtype=torch.bfloat16)
        self.corpus_dataset_path = args.corpus_dataset_path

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

        #加载编码器
        self.tokenizer = AutoTokenizer.from_pretrained(args.train_model_name)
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
        self.corpus_ds = None
        self.eval_dl = None
        self.mr_tools = MultipleRetrivalTools(self.tokenizer, args, corpus, None, self.rank)
        self.max_retrival = 3   #最大检索数量

        dist.barrier()

        # # Reward weights
        # if args.reward_weights is not None:
        #     if len(args.reward_weights) != len(reward_funcs):
        #         raise ValueError(
        #             f"Number of reward weights ({len(args.reward_weights)}) must match number of reward "
        #             f"functions ({len(reward_funcs)})"
        #         )
        #     self.reward_weights = torch.tensor(args.reward_weights, dtype=torch.bfloat16, device=self.device)
        # else:
        #     self.reward_weights = torch.ones(len(reward_funcs), dtype=torch.bfloat16, device=self.device)


    def data_collator(self, features):
        """初始数据处理，为了方便后续插入新内容，需要返回prompts"""
        prompts, queries, corpus_ids = [], [], []

        # 首先根据问题以及提示训练input
        for feature in features:
            prompt = [{"role": "system", "content": self.mr_tools.first_prompt},
                      {"role": "user", "content": "Query: " + feature["question"]}]
            prompts.extend([prompt] * self.num_generations)
            queries.append(feature["question"])
            corpus_ids.append(feature["target_indices"])

        system_user_chat = self.tokenizer.apply_chat_template(
            prompts,
            continue_final_message=False,
            tokenize=False,
            add_generation_prompt=True,
        )  # 只有询问
        # 因为apply_chat_template有bos和eos，所以我们不需要设置，且因为pad也为eos，可以让模型学会生成eos
        batch = self.tokenizer(system_user_chat, padding=True, truncation=True, return_tensors="pt",
                          padding_side="left", add_special_tokens=False)

        return batch, queries, corpus_ids, prompts

    def eval_data_collator(self, features):
        """初始数据处理，为了方便后续插入新内容，需要返回prompts"""
        prompts, queries, corpus_ids = [], [], []

        # 首先根据问题以及提示训练input
        for feature in features:
            prompt = [{"role": "system", "content": self.mr_tools.first_prompt},
                      {"role": "user", "content": "Query: " + feature["question"]}]
            prompts.append(prompt)
            queries.append(feature["question"])
            corpus_ids.append(feature["target_indices"])

        system_user_chat = self.tokenizer.apply_chat_template(
            prompts,
            continue_final_message=False,
            tokenize=False,
            add_generation_prompt=True,
        )  # 只有询问
        # 因为apply_chat_template有bos和eos，所以我们不需要设置，且因为pad也为eos，可以让模型学会生成eos
        batch = self.tokenizer(system_user_chat, padding=True, truncation=True, return_tensors="pt",
                          padding_side="left", add_special_tokens=False)

        return batch, queries, corpus_ids, prompts

    def prepare_dataloader(self, rank, world_size, batch_size=8):
        """数据准备阶段，需要构建训练和测试数据集，本质上这两个是一样的，不过测试只构建一次而已，且需要进行分布式"""

        train_ds = load_from_disk(self.train_dataset_path)
        eval_ds = load_from_disk(self.test_dataset_path)
        self.corpus_ds = load_from_disk(self.corpus_dataset_path)

        split_dataset = eval_ds.train_test_split(
            test_size=self.eval_ds_ratio,
            seed=42  # 固定随机种子
        )
        eval_ds = split_dataset["test"]

        train_collator = self.data_collator
        eval_collator = self.eval_data_collator

        # 验证集采样器（分布式+不shuffle）
        eval_sampler = DistributedSampler(
            eval_ds,
            num_replicas=world_size,
            rank=rank,
            shuffle=False  # 验证集不需要shuffle
        )

        # 创建训练数据加载器
        train_dataloader = DataLoader(
            train_ds,
            batch_size=self.accumulation_steps,  #为了加快速度，将梯度累积的所有批在同一时刻生成
            num_workers=0,
            pin_memory=True,
            collate_fn=train_collator,
        )

        # 创建验证数据加载器
        self.eval_dl = DataLoader(
            eval_ds,
            batch_size=batch_size,
            sampler=eval_sampler,
            num_workers=0,  #全部都只能设置为0,避免同时打开太多文件
            pin_memory=True,
            collate_fn=eval_collator
        )
        self.mr_tools.corpus_ds = self.corpus_ds
        return train_dataloader


    """准备输入数据 """
    def prepare_inputs(self, outputs, logit_to_keep,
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
            combined_rewards = torch.cat(gathered_list, dim=0)
            # 计算本地数据列和 (shape [2])
            local_sum = combined_rewards.sum(dim=0)
            # 计算全局均值
            global_mean = (local_sum / combined_rewards.shape[0]) * self.reward_weights

            rewards = (combined_rewards * self.reward_weights.unsqueeze(0)).sum(dim=1)

            # Compute grouped-wise rewards，计算每个组的平均值和方差
            mean_grouped_rewards = rewards.view(-1, self.num_generations * world_size).mean(dim=1)
            std_grouped_rewards = rewards.view(-1, self.num_generations * world_size).std(dim=1)

            # Normalize the rewards to compute the advantages，将每个均值以及方差都拷贝生成数量次，用于每个分数的计算
            mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations * world_size, dim=0)
            std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations * world_size, dim=0)
            advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)  # 得到每个生成的标准化分数

            # advantages = spread_tensors(advantages, self.rank)    #分配出每个设备的对应优势分数
            local_advantages = advantages[self.rank * self.num_generations:(self.rank + 1) * self.num_generations]
            per_token_logs = self._get_per_token_logps(ref_model, outputs, None, logit_to_keep)
            mask_outputs = outputs[:, -logit_to_keep:]   #避免最初的eos的影响
            #测试舍去填充部分的损失

            is_eos = mask_outputs == self.tokenizer.eos_token_id
            eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=self.device)
            eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
            sequence_indices = torch.arange(is_eos.size(1), device=self.device).expand(is_eos.size(0), -1)
            completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()  # 遮蔽除了EOS后面的所有token，不遮蔽EOS
        return {
            # "inputs": inputs,
            "outputs": outputs,
            "ref_per_token_logps": per_token_logs,
            "completion_mask": completion_mask,
            "logits_to_keep": logit_to_keep,
            "advantages": local_advantages,
            "global_mean": global_mean.to("cpu")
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

    def train_step(self, model, rag_model, inputs, prompts, target_ids, ori_queries):
        """这是执行一轮训练数据生成的函数，因为这里有奖励函数，所以在这里进行统一控制mt_tools"""
        step_list = self.mr_tools.train_batch_first(model, rag_model, inputs, prompts,
                                                  self.train_generation_config)
        #先对第一轮结果进行打分，也就是检索分数和格式分数，注意每一轮时独立的，可以理解为只判断每一个response是独立打分的
        first_reward = []
        for i in range(self.accumulation_steps):
            start, end = i * self.num_generations, (i + 1) * self.num_generations
            first_reward.append(get_first_reward(self.first_reward, step_list[0]["responses"][start:end],
                                step_list[0]["indices"][start:end],
                                step_list[0]["extract_dict"][start:end], target_ids[i], self.reward_weights))
        # first_reward = get_first_reward(self.first_reward, step_list[0]["responses"], step_list[0]["indices"],
        #                                 step_list[0]["extract_dict"], target_ids, self.reward_weights)
        first_reward = torch.vstack(first_reward)
        # 在首轮打分中应该加入一个重复剔除，也就是已经选择的目标从列表中剔除的效果，避免重复选择
        step_list[0]["reward"] = first_reward
        retrival_reward = first_reward[:, self.retrieve_index]
        #在打分结束后，继承第一轮打分的分数，进行第二轮打分，因为第二轮受到第一轮影响，需要继承第一轮的分数
        second_queries, query_errors = [i["query"] for i in step_list[1]["extract_dict"]], \
            [i["query_error"] for i in step_list[1]["extract_dict"]]
        embeddings_queries = rag_model.encode_queries(second_queries)
        docs, indices, sec_select = self.mr_tools.gather_extract_docs(embeddings_queries, query_errors, self.rank,
                                                select_ids=step_list[0]["select_ids"])    #有新的检索才需要进行检索
        second_reward = []
        for i in range(self.accumulation_steps):
            start, end = i * self.num_generations, (i + 1) * self.num_generations
            second_reward.append(
                get_second_reward(self.second_reward, step_list[1]["responses"][start:end],
                                indices[start:end], step_list[1]["extract_dict"][start:end],
                                target_ids[i], self.reward_weights,
                                retrival_reward[start:end], self.retrieve_index,
                                step_list[0]["select_ids"][start:end])
            )
        second_reward = torch.vstack(second_reward)
        # second_reward = get_second_reward(self.second_reward, step_list[1]["responses"], indices,
        #                                 step_list[1]["extract_dict"], target_ids, self.reward_weights, retrival_reward,
        #                                   self.retrieve_index, step_list[0]["select_ids"])
        #存储检索到的结果
        sec_select = [step_list[0]["select_ids"][i] + select for i, select in enumerate(sec_select)]
        step_list[1]["reward"] = second_reward
        step_list[1]["select_ids"] = sec_select
        #第二轮打分结束后需要保存分数结果，在需要检索的部分中选择出最高分（第二轮最高分，进行后续检索，也就是不断迭代）
        queries = [[step_list[0]["extract_dict"][i]["query"], step_list[1]["extract_dict"][i]["query"]]
                   for i in range(len(step_list[1]["responses"]))]  #存储所有生成的查询，用于迭代理解
        infos = [[step_list[1]["extract_dict"][i]["info"]]
                   for i in range(len(step_list[1]["responses"]))]  #存储所有生成的查询，用于迭代理解
        # 未测试这里
        retrival, all_doc, all_prompts, all_queries, all_info, all_selected = [], [], [], [], [], []
        for i in range(self.accumulation_steps):
            start, end = i * self.num_generations, (i + 1) * self.num_generations
            doc, dict, query, info = docs[start:end], \
                step_list[1]["extract_dict"][start:end], queries[start:end],infos[start:end]
            is_retrieval, choose_index = select_better_need_retrieve(second_reward[start:end], dict)
            if is_retrieval:
                all_doc.append(doc[choose_index])
                all_queries.append(query[choose_index])
                all_info.append(info[choose_index])
                all_selected.extend([sec_select[start:end][choose_index]] * self.num_generations) #方便后续筛选
            else:
                all_doc.append(None)
                all_queries.append(None)
                all_info.append(None)
            retrival.append(is_retrieval)

        #尝试迭代生成
        for i in range(self.max_retrival):
            need_gen, batch, prompts = self.mr_tools.multi_generation(retrival, all_doc,
                                                                              self.num_generations, ori_queries,
                                                                              all_queries, all_info)
            if not need_gen:
                break   #完成就不需要再生成了
            inputs = {k: v.to(model.device) for k, v in batch.items()}
            outputs = model.generate(**inputs, generation_config=self.train_generation_config)
            extract_dict, responses, logits_to_keep = self.mr_tools.extract_generate(inputs, outputs, get_info_query_dict)

            # 在打分结束后，继承第一轮打分的分数，进行第二轮打分，因为第二轮受到第一轮影响，需要继承第一轮的分数
            queries, errors = [i["query"] for i in extract_dict], \
                [i["query_error"] for i in extract_dict]
            infos = [i["info"] for i in extract_dict]  # 存储所有生成的查询，用于迭代理解
            embeddings_queries = rag_model.encode_queries(queries)
            docs, indices, sec_select = self.mr_tools.gather_extract_docs(embeddings_queries, errors,
                                                                          self.rank, all_selected)  # 有新的检索才需要进行检索
            sec_select = [all_selected[i] + select for i, select in enumerate(sec_select)]
            # cur_target = [ for is_re in retrival]
            multi_reward, true_index, all_selected = [], 0, []
            for j, is_re in enumerate(retrival):
                if is_re:
                    start, end = true_index * self.num_generations, (true_index + 1) * self.num_generations
                    tem_reward = get_second_reward(self.second_reward, responses[start:end],
                                          indices[start:end], extract_dict[start:end],
                                          target_ids[j], self.reward_weights,
                                          retrival_reward[start:end], self.retrieve_index,
                                          sec_select[start:end])
                    multi_reward.append(tem_reward)
                    true_index += 1

                    doc, dict, query, info = docs[start:end], \
                        extract_dict[start:end], queries[start:end], infos[start:end]
                    is_retrieval, choose_index = select_better_need_retrieve(tem_reward, dict)
                    retrival[j] = is_retrieval
                    if is_retrieval:
                        all_doc[j] = doc[choose_index]
                        all_queries[j] = query[choose_index]
                        all_info[j] = info[choose_index]
                        all_selected.append(sec_select[start:end][choose_index] * self.num_generations)  # 方便后续筛选
                    else:
                        all_doc[j] = None
                        all_queries[j] = None
                        all_info[j] = None

            multi_reward = torch.vstack(multi_reward)
            save = {"retrival": retrival, "prompts": prompts, "responses": responses, "extract_dict": extract_dict,
                    "reward": multi_reward}
            step_list.append(save)
            # 之后保存，基本上上面判断还需不需要检索就差不多了


            # print(responses)

        print(step_list)


    def _grpo_kl(self, pi_logprob, pi_ref_logprob):
        # return pi_ref_logprob.exp() / pi_logprob.exp() - (pi_ref_logprob - pi_logprob) - 1
        return torch.exp(pi_ref_logprob - pi_logprob) - (pi_ref_logprob - pi_logprob) - 1

    def compute_loss(self, inputs, model):
        # Compute the per-token log probabilities for the model
        epsilon, group_num = 0.1, 1
        # input_ids, atten = inputs["inputs"]["input_ids"], inputs["inputs"]["attention_mask"]
        logits_to_keep = inputs["logits_to_keep"]
        completion_mask = inputs["completion_mask"]

        torch.cuda.empty_cache()
        per_token_logps = self._get_per_token_logps(model, inputs["outputs"], None, logits_to_keep)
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
    def evaluate(self, generate_model, ref_model, rag_model, extractor, corpus_index, pbar, xls_saver, use_grpo=False):
        """进行能力评估，对于初始阶段，不需要grpo"""
        #首先调整模式，进入评估模式
        generate_model.eval()

        #生成所有的问题，之所以一开始就这么做，因为这样不用反复切换设备
        error_sum, generate_len = torch.zeros(1, dtype=torch.int32), torch.zeros(1, dtype=torch.float32)
        final_query, target_ids, ori_query = [], [], []    #临时存储设备的所有数据，方便计算最终概率
        #开始遍历测试集合
        for index, batch in enumerate(self.eval_dl):
            inputs, ori_queries, targets = batch
            if use_grpo:
                torch.cuda.empty_cache()
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    outputs = generate_model.generate(**inputs, generation_config=self.eval_generation_config)
                    query_len = inputs["input_ids"].shape[1]
                    generate_len += outputs.shape[1] - query_len
                    #遍历提取出来的结果
                    for i in range(outputs.shape[0]):
                        full_response = self.tokenizer.decode(outputs[i, query_len - 2:])
                        # print(full_response)
                        new_query, is_error, _ = extractor(full_response, ori_queries[i])
                        if is_error:
                            error_sum += 1
                        final_query.append(new_query)
                        ori_query.append(ori_queries[i])
                        target_ids.append(targets[i])
            else:
                for i in range(len(ori_queries)):
                    ori_query.append(ori_queries[i])
                    target_ids.append(targets[i])

            if self.rank == 0:
                pbar.set_postfix({"generate info": index, "Total": len(self.eval_dl)})

        rag_model.model.to(self.device)
        ref_model.to("cpu")
        generate_model.to("cpu")

        sum_acc, sum_v, rewrite_acc = torch.zeros(1, dtype=torch.int32),torch.zeros(1, dtype=torch.int32),\
            torch.zeros(1, dtype=torch.int32)
        # 由于有多个id，需要改变
        for i in range(0, len(ori_query), self.eval_batch_size):
            end = min(i + self.eval_batch_size, len(ori_query))
            queries, targets = ori_query[i: end], target_ids[i: end]
            embeddings_queries = rag_model.encode_queries(queries, batch_size=self.eval_batch_size * 2)
            distances, indices = corpus_index.search(embeddings_queries, k=10)
            for index_line, target_line in zip(indices, targets):
                for target in target_line:
                    if target in index_line:
                        sum_acc += 1
                        break
                sum_v += 1
            if self.rank == 0:
                pbar.set_postfix({"eval ori query": i // self.eval_batch_size, "Total": len(ori_query) // self.eval_batch_size})

        dist.all_reduce(sum_acc, op=dist.ReduceOp.SUM)
        dist.all_reduce(sum_v, op=dist.ReduceOp.SUM)
        dist.all_reduce(error_sum, op=dist.ReduceOp.SUM)
        format_error = error_sum.item() / float(sum_v.item())
        acc = sum_acc.item() / float(sum_v.item())

        generate_len = generate_len / len(self.eval_dl)
        dist.all_reduce(generate_len, op=dist.ReduceOp.SUM)
        generate_len = generate_len / dist.get_world_size()
        if self.rank == 0:
            print(f"原始准确度为{acc}")
            xls_saver.update("ori acc", acc)
        if use_grpo:
            for i in range(0, len(final_query), self.eval_batch_size):
                end = min(i + self.eval_batch_size, len(final_query))
                queries, targets = final_query[i: end], target_ids[i: end]
                embeddings_queries = rag_model.encode_queries(queries)
                distances, indices = corpus_index.search(embeddings_queries, k=10)
                for index_line, target_line in zip(indices, targets):
                    for target in target_line:
                        if target in index_line:
                            rewrite_acc += 1
                            break
                if self.rank == 0:
                    pbar.set_postfix({"eval final query": i // self.eval_batch_size, "Total": len(final_query) // self.eval_batch_size})

            dist.all_reduce(rewrite_acc, op=dist.ReduceOp.SUM)  #对重写结果求和
            if self.rank == 0:
                rewrite_acc = rewrite_acc.item() / float(sum_v.item())
                xls_saver.update("format_error", format_error)
                xls_saver.update("rewriter acc", rewrite_acc)
                xls_saver.update("generate_len", generate_len.item())
                print(f"提升了{rewrite_acc - acc} 格式错误率{format_error}")
            acc = rewrite_acc
        generate_model.train()
        return 1.0 - acc

