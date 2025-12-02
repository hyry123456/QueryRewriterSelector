#多次检索工具，用来辅助多次检索流程
import torch
import re
import numpy as np
import torch.distributed as dist

def get_query_dict(text):
    flags = re.DOTALL  # so dot matches newlines
    out = {}
    for tag in ("think", "query"):
        m = re.search(fr"<{tag}>(.*?)</{tag}>", text, flags)
        if m:
            out[tag] = m.group(1).strip()
            text = text.replace(out[tag], "")   #替换避免重叠
        else:
            out[tag] = None
    query = "None" if out['query'] is None else out['query']
    is_errors = True if out['query'] is None else False
    extract_dict = {"query": query, "query_error": is_errors}
    return extract_dict


def get_info_query_dict(text):
    flags = re.DOTALL  # so dot matches newlines
    out = {}
    for tag in ("think", "info", "query"):
        m = re.search(fr"<{tag}>(.*?)</{tag}>", text, flags)
        if m:
            out[tag] = m.group(1).strip()
            text = text.replace(out[tag], "")   #替换避免重叠
        else:
            out[tag] = None
    info = "None" if out['info'] is None else out['info']
    query = "None" if out['query'] is None else out['query']
    query_errors = True if out['query'] is None else False
    info_errors = True if out['info'] is None else False
    extract_dict = {"query": query, "info": info, "query_error": query_errors, "info_error": info_errors}
    return extract_dict


def get_first_reward(reward_funcs, responses, indices, dicts, target_ids, reward_weight):
    #第一轮一定有检索，先计算检索得分
    errors = [i["query_error"] for i in dicts]      #第一轮评估，直接提取第一轮
    reward_kwargs = {"step_response": responses, "indices": indices, "target_ids": target_ids, "dicts": dicts,
                     "errors": errors, "select_ids": [[]] * indices.shape[0]}    #第一轮没选过
    rewards_per_func = torch.zeros((len(responses), len(reward_funcs)), dtype=torch.float32)
    for i, reward_func in enumerate(reward_funcs):
        output_reward_func = reward_func(**reward_kwargs)  # 只指定两个主要参数，需要就另外获取
        rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device="cpu")    #先放cpu

    return rewards_per_func * reward_weight


def get_second_reward(reward_funcs, responses, indices, dicts, target_ids, reward_weight, pre_reward,
                      retrival_index, select_ids):
    """第二轮检索，需要分别按照情况检索，也就是给分需要根据情况来判断"""
    errors = [i["query_error"] for i in dicts]      #第一轮评估，直接提取第一轮
    reward_kwargs = {"step_response": responses, "indices": indices, "target_ids": target_ids, "dicts": dicts,
                     "errors": errors, "select_ids": select_ids}
    rewards_per_func = torch.zeros((len(responses), len(reward_funcs)), dtype=torch.float32)
    for i, reward_func in enumerate(reward_funcs):
        output_reward_func = reward_func(**reward_kwargs)  # 只指定两个主要参数，需要就另外获取
        rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device="cpu")    #先放cpu

    #对于检索正确的部分，也就是没有query的部分，评估历史最高分
    for index, error in enumerate(errors):
        if error:
            rewards_per_func[index, retrival_index] = pre_reward[index] #错误时根据历史最高值打分
        else:
            rewards_per_func[index, retrival_index] = rewards_per_func[index, retrival_index] \
                                                      * reward_weight[retrival_index]   #避免叠加导致数据变大
    return rewards_per_func


def select_better_need_retrieve(rewards, dicts):
    """选择最好的需要进一步查询的版本作为训练数据"""
    query_batch = []
    for i, dict in enumerate(dicts):
        if not dict["query_error"]:
            query_batch.append([torch.sum(rewards[i]).item(), i])
    world_size = dist.get_world_size()
    gathered_list = [None] * world_size
    dist.all_gather_object(gathered_list, query_batch)  # 这个数据是自动按照rank顺序收集的，不用担心搞混
    all_query = [i for line in gathered_list for i in line]  # 展开为一行

    if len(all_query) == 0:
        return False, None

    sorted_data = sorted(all_query, key=lambda x: x[0], reverse=True)  # 按score降序排序
    return True, sorted_data[0][1]



def save_train_data(step_list, begin_prompts, responses, extract_dict):
    """用来保存训练数据，目前只保存生成的内容以及一开始的生成数据，不确定这样够不够"""
    step_list.append({"responses": responses, "begin_prompts": begin_prompts, "extract_dict": extract_dict})


class MultipleRetrivalTools:
    first_prompt = "Consider the details of the query, analyze and solve which information needs to be retrieved for " \
                   "the query, and generate a query for retrieval. The reply format is as follows: " \
                   "<think>\n...\n</think>\n<query>...rewrite query...</query>."

    second_prompt = "Please analyze the following documents and extract the information related to the query. " \
                    "Also, determine whether the extracted information can be used to answer the question. " \
                    "If it can, only generate the extracted content; otherwise, a new query needs to be generated to " \
                    "retrieve the missing content. The reply format is as follows: " \
                    "<think>\n...\n</think>\n<info>...information related...</info>" \
                    "\n(if need:<query>...new query...</query>.)\n"

    multi_prompt = "Please analyze the following query and the summarized information, as well as the last query " \
                   "and the documents found. Determine whether this content can answer the query raised " \
                   "by the user. If so, summarize all the content that can answer the query; otherwise, " \
                   "a new query needs to be generated to retrieve the missing content. The reply format is " \
                   "as follows: <think>\n...\n</think>\n<info>...information related...</info>" \
                   "\n(if need:<query>...new query...</query>.)\n" \


    def __init__(self, tokenizer, args, corpus, corpus_ds, rank):
        self.tokenizer = tokenizer
        self.top_k = args.top_k
        self.doc_count = args.doc_count
        self.corpus = corpus
        self.corpus_ds = corpus_ds
        self.rank = rank

    def extract_generate(self, inputs, outputs, extractor):
        """简单提取生成的数据，判断出哪些是有效生成，哪些不是"""
        query_len = inputs["input_ids"].shape[1]  # 这个其实就是词数量，因为我们每一轮数据都是一个
        logits_to_keep = outputs.shape[1] - query_len
        responses, extracted_dicts = [], []
        for index in range(outputs.shape[0]):
            response = self.tokenizer.decode(outputs[index, query_len:])    #只使用生成的数据，避免影响后续提取
            temp = self.tokenizer.decode(outputs[index, :])
            extract_dict = extractor(response)
            extracted_dicts.append(extract_dict)
            responses.append(response)
        return extracted_dicts, responses, logits_to_keep

    def extract_docs(self, embeddings_queries, errors):
        """从生成的结果中提取最终文档"""
        #提取检索结果，执行好后直接放到cpu，避免影响后续生成
        distances, indices = self.corpus.search_gpu(embeddings_queries, k=self.top_k, to_cpu=True)
        docs = []
        #遍历每个问题，判断提取出来的最终结果
        for i, index in enumerate(indices):
            doc = []    #只存储前k个
            if errors[i]:
                docs.append(["The problem does not conform to the format and the extraction failed."])
            else:
                for j in range(self.doc_count):
                    doc.append(self.corpus_ds[int(index[j])]["doc"])
                docs.append(doc)
        return docs, indices

    def gather_extract_docs(self, embeddings_queries, errors, rank, select_ids=None):
        """聚合检索，因为有分布检索的情况"""
        world_size = dist.get_world_size()
        gathered_list = [None] * world_size
        dist.all_gather_object(gathered_list, embeddings_queries)  # 这个数据是自动按照rank顺序收集的，不用担心搞混
        all_distance, all_indices = [], []
        if rank == 0:
            for embs in gathered_list:
                distances, indices = self.corpus.search_gpu(embs, k=self.top_k, to_cpu=True)
                all_distance.append(distances)
                all_indices.append(indices)
        #同步数据
        dist.broadcast_object_list(all_indices, src=0)
        dist.broadcast_object_list(all_distance, src=0)
        distances, indices = all_distance[rank], all_indices[rank]
        docs, selected = [], []
        #遍历每个问题，判断提取出来的最终结果
        for i, index in enumerate(indices):
            doc = []    #只存储前k个
            select = []
            if errors[i]:
                docs.append(["The problem does not conform to the format and the extraction failed."])
            else:
                for j in range(self.doc_count):
                    id = int(index[j])
                    if select_ids is None or id not in select_ids[i]:
                        doc.append(self.corpus_ds[id]["doc"])
                        select.append(int(index[j]))
                docs.append(doc)
            selected.append(select)
        return docs, indices, selected

    @staticmethod
    def get_truly_response(response, end_token):
        """获取模型真实输出的数据，也就是剔除pad数据"""
        index = response.find(end_token)
        if index != -1:
            result = response[:index]
        else:
            result = response  # if not found, take all
        return result

    def second_generation(self, prompts, docs, responses):
        """第二轮生成，也就是判断输入的信息并插入检索到的doc"""
        for i in range(len(prompts)):
            prompt = prompts[i]
            prompt.append({"role": "assistant", "content": self.get_truly_response(responses[i],
                                                                                   self.tokenizer.eos_token)})
            # prompt.append([{"role": "system", "content": second_prompt}])

            doc_str = "Document:\n"
            for doc in docs[i]:
                doc_str += f"<doc>{doc}</doc>\n"
            prompt.append({"role": "user", "content": self.second_prompt + doc_str})
        system_user_chat = self.tokenizer.apply_chat_template(
            prompts,
            continue_final_message=False,
            tokenize=False,
            add_generation_prompt=True,
        )  # 只有询问
        # 因为apply_chat_template有bos和eos，所以我们不需要设置，且因为pad也为eos，可以让模型学会生成eos
        batch = self.tokenizer(system_user_chat, padding=True, truncation=True, return_tensors="pt",
                          padding_side="left", add_special_tokens=False)

        tems = []
        for i in range(batch["input_ids"].shape[0]):
            tem = self.tokenizer.decode(batch["input_ids"][i, :])
            tems.append(tem)

        # 新增检查逻辑
        input_ids = batch["input_ids"]
        vocab_size = len(self.tokenizer.vocab)

        # 断言所有token ID在合理范围内（0 <= id < vocab_size）
        assert torch.all(input_ids >= 0), f"存在负数token ID：{input_ids[input_ids < 0]}"
        assert torch.all(
            input_ids < vocab_size), f"存在超出词汇表({vocab_size})的ID：{input_ids[input_ids >= vocab_size]}"

        return batch, prompts

    def second_generation(self, prompts, docs, responses):
        """第二轮生成，也就是判断输入的信息并插入检索到的doc"""
        for i in range(len(prompts)):
            prompt = prompts[i]
            prompt.append({"role": "assistant", "content": self.get_truly_response(responses[i],
                                                                                   self.tokenizer.eos_token)})
            # prompt.append([{"role": "system", "content": second_prompt}])

            doc_str = "Document:\n"
            for doc in docs[i]:
                doc_str += f"<doc>{doc}</doc>\n"
            prompt.append({"role": "user", "content": self.second_prompt + doc_str})
        system_user_chat = self.tokenizer.apply_chat_template(
            prompts,
            continue_final_message=False,
            tokenize=False,
            add_generation_prompt=True,
        )  # 只有询问
        # 因为apply_chat_template有bos和eos，所以我们不需要设置，且因为pad也为eos，可以让模型学会生成eos
        batch = self.tokenizer(system_user_chat, padding=True, truncation=True, return_tensors="pt",
                          padding_side="left", add_special_tokens=False)

        tems = []
        for i in range(batch["input_ids"].shape[0]):
            tem = self.tokenizer.decode(batch["input_ids"][i, :])
            tems.append(tem)

        # 新增检查逻辑
        input_ids = batch["input_ids"]
        vocab_size = len(self.tokenizer.vocab)

        # 断言所有token ID在合理范围内（0 <= id < vocab_size）
        assert torch.all(input_ids >= 0), f"存在负数token ID：{input_ids[input_ids < 0]}"
        assert torch.all(
            input_ids < vocab_size), f"存在超出词汇表({vocab_size})的ID：{input_ids[input_ids >= vocab_size]}"

        return batch, prompts

    def multi_generation(self, retrival, docs, num_generations, ori_queries, queries, infos):
        """第三轮生成，也就是判断输入的信息并插入检索到的doc"""
        prompts = []
        for i, is_re in enumerate(retrival):
            if is_re:
                #初始化结构
                content = "Content:\n"
                for j, info in enumerate(infos[i]):
                    content += f"Query: {queries[i][j]}\n Information: {info}\n"
                content += f"Last Query: {queries[i][-1]}\n Document:\n"
                for j, doc in enumerate(docs[i]):
                    content += f"<doc>{doc}</doc>\n"
                prompt = [{"role": "system", "content": self.multi_prompt + content}]
                prompt.append({"role": "user", "content": "Query: " + ori_queries[i]})
                prompts.extend([prompt] * num_generations)

        if len(prompts) == 0:
            return False, None, None

        system_user_chat = self.tokenizer.apply_chat_template(
            prompts,
            continue_final_message=False,
            tokenize=False,
            add_generation_prompt=True,
        )  # 只有询问
        # 因为apply_chat_template有bos和eos，所以我们不需要设置，且因为pad也为eos，可以让模型学会生成eos
        batch = self.tokenizer(system_user_chat, padding=True, truncation=True, return_tensors="pt",
                          padding_side="left", add_special_tokens=False)

        return True, batch, prompts


    @torch.no_grad()
    def train_batch_first(self, model, rag_model, inputs, begin_prompts, generation_config):
        """进行一轮数据生成，只进行一轮简单的数据生成，外部打分进行评估"""
        step_list = []
        #首先进行第一轮的生成，得到回复以及对应的内容
        outputs = model.generate(**inputs, generation_config=generation_config)
        extract_dict, responses, logits_to_keep = self.extract_generate(inputs, outputs, get_query_dict)
        query_errors, extracted_queries = [i["query_error"] for i in extract_dict], [i["query"] for i in extract_dict]

        save_train_data(step_list, begin_prompts, responses, extract_dict)

        embeddings_queries = rag_model.encode_queries(extracted_queries)
        docs, indices, select_ids = self.gather_extract_docs(embeddings_queries, query_errors, self.rank)
        step_list[0]["indices"] = indices
        step_list[0]["select_ids"] = select_ids

        inputs, prompts = self.second_generation(begin_prompts, docs, responses)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        outputs = model.generate(**inputs, generation_config=generation_config)

        extract_dict, responses, logits_to_keep = self.extract_generate(inputs, outputs, get_info_query_dict)
        save_train_data(step_list, prompts, responses, extract_dict)
        return step_list
        # 需要从中提取出info和query
        #
        #
        # 未完成，注意提取后需要进行存储，每一步存储一次

    def train_multi_retrieve(self, retrival, choose,
                             step_list, ori_queries, max_retrieve, num_generations,
                             model, rag_model):
        for i in range(max_retrieve):
            is_com, batch, prompts, retrival = self.multi_generation(retrival, choose[1], num_generations,
                                                                     ori_queries, choose[3], choose[4])



        print("123")