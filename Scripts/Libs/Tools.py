from torch.utils.data import Sampler
import math, torch, os, json
import torch.distributed as dist
import faiss
import numpy as np
import torch.nn.functional as F

def gather_objects(local_obj):
    """将每个设备的结果进行合并，创建一个对应设备数量的list，按照顺序插入数据"""
    world_size = dist.get_world_size()
    gathered_list = [None] * world_size
    dist.all_gather_object(gathered_list, local_obj)  # 这个数据是自动按照rank顺序收集的，不用担心搞混
    local_obj = None
    gathered_arr = [i for line in gathered_list for i in line]  # 展开为一行
    return gathered_arr


def check_gpu_architecture(device_id=0):
    """检查gpu是否符合要求"""
    major, minor = torch.cuda.get_device_capability(device_id)
    is_sm8x = major == 8 and minor >= 0  # Ampere/Ada架构（如A100/RTX 3090）
    is_sm90 = major == 9 and minor == 0  # Hopper架构（如H100）
    return is_sm8x or is_sm90


class PartitionSampler(Sampler):
    def __init__(self, dataset_size, part_num, total_parts, shuffle=False, seed=42):
        if part_num < 1 or part_num > total_parts:
            raise ValueError("part_num 必须在 1 到 total_parts 之间")
        self.dataset_size = dataset_size
        self.part_num = part_num
        self.total_parts = total_parts

        # 生成初始索引
        indices = list(range(dataset_size))
        if shuffle:
            torch.manual_seed(seed)
            indices = torch.randperm(dataset_size).tolist()

        # 计算当前分块的范围
        part_size = math.ceil(dataset_size / total_parts)
        start = (part_num - 1) * part_size
        end = min(start + part_size, dataset_size)
        self.indices = indices[start:end]

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


class Jsonl_Saver:
    def __init__(self, filename, columns):
        """
        初始化Excel保存器
        :param filename: 文件名（如data.xlsx）
        :param columns: 列名列表（如['A','B','C']）
        """
        self.filename = filename
        self.columns = columns
        self.data = {col: 0 for col in columns}  # 当前行数据缓存
        # 提取目录路径
        dir_path = os.path.dirname(filename)

        # 创建所有缺失的父目录（exist_ok=True 避免目录已存在的错误）
        os.makedirs(dir_path, exist_ok=True)

        # 写入文件（'w'模式自动创建文件，若存在则覆盖）
        with open(filename, 'w') as f:
            pass

    def _reset_data(self):
        """重置当前行数据为全0"""
        self.data = {col: 0 for col in self.columns}

    def _add_data(self, line):
        with open(self.filename, 'a') as f:
            f.write(line)

    def update(self, column, value):
        """
        更新当前epoch的列数据
        :param column: 列名（需在初始化时定义）
        :param value: 数值
        """
        if column not in self.columns:
            raise ValueError(f"列名'{column}'未在初始化时定义")
        self.data[column] = value

    def update_new_data(self, column, value):
        """用来保存新数据的代码"""
        self.data[column] = value

    def next(self):
        """保存当前行，并初始化下一行"""
        # 按列顺序生成数据行（未设置的值自动填充0）
        line = json.dumps(self.data, ensure_ascii=False) + '\n'
        self._add_data(line)
        self._reset_data()


def merge_shard_results(all_distances, all_indices, k):
    """合并多个分片的检索结果，返回全局top-k"""
    # 将分片结果合并为可迭代的元组序列 (距离, 分片索引, 分片内索引)
    all_indices = np.hstack(all_indices)
    all_distances = np.hstack(all_distances)
    # 获取部分排序后的距离
    partitioned = np.partition(all_distances, kth=k-1, axis=1)
    # 提取前k个值
    min_values = partitioned[:, :k]
    min_indices = np.argpartition(all_distances, kth=k - 1, axis=1)[:, :k]
    # selected_indices = all_indices[min_indices]

    selected_indices = all_indices[np.arange(all_distances.shape[0])[:, None], min_indices]  # 高级索引技巧
    return min_values, selected_indices


def weighted_mean_pooling(hidden, attention_mask):
    attention_mask_ = attention_mask * attention_mask.cumsum(dim=1)
    s = torch.sum(hidden * attention_mask_.unsqueeze(-1).float(), dim=1)
    d = attention_mask_.sum(dim=1, keepdim=True).float()
    reps = s / d
    return reps


INSTRUCTION = "Represent this query for retrieving relevant documents: "


@torch.no_grad()
def encode(text_or_image_list, tokenizer, model, batch_size=3, re_mode="numpy"):
    # 初始化结果容器
    all_embeddings = []
    total_samples = len(text_or_image_list)

    # 分批处理逻辑
    for i in range(0, total_samples, batch_size):
        # 获取当前批次数据
        batch = text_or_image_list[i:i + batch_size]

        # 构建输入字典（兼容文本/图像）
        if isinstance(batch[0], str):
            batch = [INSTRUCTION + j for j in batch]     #广播设置提示，避免忘记
            inputs = {
                "text": batch,
                "image": [None] * len(batch),
                "tokenizer": tokenizer
            }
        else:
            inputs = {
                "text": [''] * len(batch),
                "image": batch,
                "tokenizer": tokenizer
            }

        # 前向计算（自动混合精度）
        with torch.amp.autocast('cuda'):
            outputs = model(**inputs)

            # 池化与归一化
            attention_mask = outputs.attention_mask
            hidden = outputs.last_hidden_state
            reps = weighted_mean_pooling(hidden, attention_mask)
            embeddings = F.normalize(reps, p=2, dim=1)

            # 转移数据到CPU并收集结果
            all_embeddings.append(embeddings.detach().cpu())

    # 合并所有批次结果
    re = torch.cat(all_embeddings)
    if re_mode == "numpy":
        return re.numpy()
    else:
        return re


class faiss_tools:
    """faiss工具，为了方便gpu处理，使用这个类来包装"""

    def __init__(self, path, device):
        self.in_cpu = True
        emb = np.load(path)
        dimension = emb.shape[1]
        self.corpus = faiss.IndexFlatL2(dimension)
        self.corpus.add(emb)

        self.gpu_resources = faiss.StandardGpuResources()
        self.gpu_index = None
        self.device = device

    def search_gpu(self, query_emb, k, to_cpu=True):
        """在gpu中进行检索"""
        if self.in_cpu:
            self.gpu_index = faiss.index_cpu_to_gpu(
                    self.gpu_resources,
                    self.device,
                    self.corpus
                )
            self.in_cpu = False

        distances, indices = self.gpu_index.search(query_emb, k)

        if to_cpu:
            del self.gpu_index
            self.gpu_index = None
            self.in_cpu = True

        return distances, indices

    def search_cpu(self, query_emb, k):
        distances, indices = self.corpus.search(query_emb, k)
        return distances, indices


    def to_cpu(self):
        if not self.in_cpu:
            del self.gpu_index
            self.gpu_index = None
            self.in_cpu = True


class faiss_tools_single:
    """faiss工具，对于向量库太大时，使用这个来统一处理"""

    def __init__(self, path, devices):
        self.in_cpu = True
        emb = np.load(path)
        dimension = emb.shape[1]
        part_size = math.ceil(emb.shape[0] / len(devices))

        self.corpus = []
        self.gpu_resources = []
        for i in range(len(devices)):
            start = i * part_size
            end = min(start + part_size, emb.shape[0])
            corpus = faiss.IndexFlatL2(dimension)
            corpus.add(emb[start: end, :])
            self.corpus.append(corpus)
            self.gpu_resources.append(faiss.StandardGpuResources())

        self.gpu_indexes = []
        self.devices = devices

    def final_k(self, all_distances, all_indices, k):
        distance, indices = np.hstack(all_distances), np.hstack(all_indices)
        sort_indices = np.argsort(distance, axis=1)
        # 重组距离数组
        sorted_distance = np.take_along_axis(distance, sort_indices, axis=1)
        # 重组索引数组
        sorted_indices = np.take_along_axis(indices, sort_indices, axis=1)
        topk_distance = sorted_distance[:, :k]  # 形状: (96, k)
        topk_indices = sorted_indices[:, :k]  # 形状: (96, k)
        return topk_distance, topk_indices


    def search_gpu(self, query_emb, k, to_cpu=True):
        """在gpu中进行检索"""
        if self.in_cpu:
            for i, device in enumerate(self.devices):
                self.gpu_indexes.append(faiss.index_cpu_to_gpu(
                    self.gpu_resources[i],
                    device,
                    self.corpus[i]
                ))
            self.in_cpu = False

        all_distances = []
        all_indices = []
        start = 0
        for i in range(len(self.devices)):
            distances, indices = self.gpu_indexes[i].search(query_emb, k)
            indices += start  # 修正索引偏移
            start += self.gpu_indexes[i].ntotal
            all_distances.append(distances)
            all_indices.append(indices)

        distance, indices = self.final_k(all_distances, all_indices, k)

        if to_cpu:
            for i in range(len(self.devices)):
                del self.gpu_indexes[0]
            # self.gpu_indexes = []
            self.in_cpu = True

        return distance, indices

    def search_cpu(self, query_emb, k):
        all_distances = []
        all_indices = []
        start = 0
        for i in range(len(self.devices)):
            distances, indices = self.corpus[i].search(query_emb, k)
            indices += start  # 修正索引偏移
            start += self.corpus[i].ntotal
            all_distances.append(distances)
            all_indices.append(indices)

        distance, indices = self.final_k(all_distances, all_indices, k)

        return distance, indices

    def to_cpu(self):
        if not self.in_cpu:
            for i in range(len(self.devices)):
                del self.gpu_indexes[0]
            self.gpu_indexes = []
            self.in_cpu = True

def gather_retrieve(corpus_tools, queries_emb, rank, k=3000, to_cpu=True, in_gpu=False):
    """聚合搜索的代码"""
    world_size = dist.get_world_size()
    gathered_list = [None] * world_size
    dist.all_gather_object(gathered_list, queries_emb)    #这个数据是自动按照rank顺序收集的，不用担心搞混
    all_indices = []
    if rank == 0:
        for embs in gathered_list:
            if in_gpu:
                distances, indices = corpus_tools.search_gpu(embs, k=k, to_cpu=False)
            else:
                distances, indices = corpus_tools.search_cpu(embs, k=k)
            all_indices.append(indices)
    else:
        for embs in gathered_list:
            all_indices.append(None)

    dist.broadcast_object_list(all_indices, src=0)
    # print(all_indices)
    if to_cpu and in_gpu:
        corpus_tools.to_cpu()
    return all_indices[rank]


def save_qwen_lora(model, tokenizer, generation_config, out_path, step):
    out_path = out_path + f"/global_step_{step}"
    print(f"保存于 {out_path}")
    model.save_pretrained(out_path + "/grpo_model_format")  # 保存为lora
    tokenizer.save_pretrained(out_path + "/grpo_model_format")  # 保存token
    generation_config.save_pretrained(out_path + "/grpo_model_format")
