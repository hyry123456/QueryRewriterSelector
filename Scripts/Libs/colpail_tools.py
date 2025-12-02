import torch
import torch.distributed as dist
import glob, os, math
import bisect


class eval_images_collator:
    def __init__(self, rag_processor):
        self.rag_processor = rag_processor
    def __call__(self, features):
            """评估模型需要进行两轮计算，这一轮提取图片数据进行编码"""
            images, ids = [], []
            for feature in features:
                images.append(feature["image"])
                ids.append(feature["image_id"])
            # all_batch = self.rag_processor.process_images(images)
            return images, ids


def colqwen_encode_processed(all_batch, model, pbar=None, batch_size=3):
    if len(all_batch.data) == 2:
        value_maps = ["input_ids", "attention_mask"]
    else:
        value_maps = ["input_ids", "attention_mask", "pixel_values", "image_grid_thw"]

    total_len = all_batch["input_ids"].shape[0]
    image_embeddings = []
    for i in range(0, total_len, batch_size):
        start_idx = i
        end_idx = min(i + batch_size, total_len)
        device = model.device
        # 获取当前批次数据
        sub_batch = {name: all_batch.data[name][start_idx:end_idx].to(device) for name in value_maps}

        outputs = model(**sub_batch)
        image_embeddings.append(outputs.cpu())  # 释放显存
        if pbar is not None:
            pbar.set_postfix({"colpail embedding": i, "Total": total_len})

    final_embeddings = torch.cat(image_embeddings, dim=0)
    return final_embeddings


def colpail_encode_processed(all_batch, model, pbar=None, batch_size=3):
    if len(all_batch.data) == 2:
        value_maps = ["input_ids", "attention_mask"]
    else:
        value_maps = ["input_ids", "attention_mask", "pixel_values"]

    total_len = all_batch["input_ids"].shape[0]
    image_embeddings = []
    # 初始化动态批次大小
    dynamic_batch_size = batch_size  # 初始值

    i = 0
    while i < total_len:
        # 计算当前批次范围
        start_idx = i
        end_idx = min(i + dynamic_batch_size, total_len)
        device = model.device

        # 尝试处理当前批次
        while dynamic_batch_size > 0:
            try:
                # 截取子批次（避免越界）
                sub_batch = {name: all_batch[name][start_idx:end_idx].to(device) for name in value_maps}

                # 前向计算
                outputs = model(**sub_batch)
                image_embeddings.append(outputs.cpu())  # 释放显存

                # 更新进度条
                if pbar is not None:
                    pbar.set_postfix({"batch_size": dynamic_batch_size, "progress": f"{i}/{total_len}"})

                i = end_idx  # 移动索引到下一批次起始位置
                break  # 成功处理，退出重试循环

            except RuntimeError as e:
                if 'CUDA out of memory' in str(e) and dynamic_batch_size > 1:
                    # 显存不足时：清空缓存、批次大小减半
                    torch.cuda.empty_cache()
                    dynamic_batch_size = max(1, dynamic_batch_size // 2)  # 至少为1
                    end_idx = min(i + dynamic_batch_size, total_len)  # 更新批次结束索引
                    print(f"OOM! Retrying with reduced batch_size: {dynamic_batch_size}")

                elif dynamic_batch_size == 1:
                    # 批次大小已降至1仍失败，抛出最终错误
                    raise RuntimeError(f"Failed at batch_size=1: {e}")

                else:
                    # 非显存错误直接抛出
                    raise e


    # for i in range(0, total_len, batch_size):
    #     start_idx = i
    #     end_idx = min(i + batch_size, total_len)
    #     device = model.device
    #     # 获取当前批次数据
    #     sub_batch = {name: all_batch.data[name][start_idx:end_idx].to(device) for name in value_maps}
    #
    #     outputs = model(**sub_batch)
    #     image_embeddings.append(outputs.cpu())  # 释放显存
    #     if pbar is not None:
    #         pbar.set_postfix({"colpail embedding": i, "Total": total_len})
    #
    final_embeddings = torch.cat(image_embeddings, dim=0)
    return final_embeddings



class colpail_tools:
    """colpail_tools的工具，用来保存以及读取模型"""
    def __init__(self, processor):
        self.processor = processor

    def save_datas(self, datas, save_dir, rank):
        n = len(datas)
        world_size = dist.get_world_size()
        gathered_list = [None] * world_size
        dist.all_gather_object(gathered_list, n)  # 这个数据是自动按照rank顺序收集的，不用担心搞混

        begin_index = 0
        for i in range(0, rank):
            begin_index += gathered_list[i]

        # 递归创建父目录（含多级目录）
        os.makedirs(save_dir, exist_ok=True)  # exist_ok=True防止目录已存在的错误[5,7](@ref)

        for save_index in range(len(datas)):
            torch.save(datas[save_index], f"{save_dir}/data_{begin_index + save_index}.pt")

    def get_begin_index(self, local_size, rank):
        """因为全部存储显存不够，因此尝试分布式存储，这里确定偏移量"""
        world_size = dist.get_world_size()
        gathered_list = [None] * world_size
        dist.all_gather_object(gathered_list, local_size)  # 这个数据是自动按照rank顺序收集的，不用担心搞混

        begin_index = 0
        for i in range(0, rank):
            begin_index += gathered_list[i]

        return begin_index

    def save_one_datas(self, data, save_dir, index):
        os.makedirs(save_dir, exist_ok=True)  # exist_ok=True防止目录已存在的错误[5,7](@ref)
        torch.save(data, f"{save_dir}/data_{index}.pt")

    def clear_folder_safely(self, folder_path):
        os.makedirs(folder_path, exist_ok=True)  # exist_ok=True防止目录已存在的错误[5,7](@ref)
        for filename in os.listdir(folder_path):
            file_path = os.path.join(folder_path, filename)
            if os.path.isfile(file_path):
                os.remove(file_path)  # 删除文件[1,6](@ref)
            else:
                # 若需删除子目录，可替换为 shutil.rmtree(file_path)
                pass

    def count_pt_files(self, dir):
        return len(glob.glob(f"{dir}/*.pt"))

    def get_relate_score(self, queries_embs, save_dir, pbar=None):
        pt_count = self.count_pt_files(save_dir)
        final_scores = []
        for i in range(pt_count):
            image_embs = torch.load(f"{save_dir}/data_{i}.pt").to(queries_embs.device)
            scores = self.processor.score_multi_vector(queries_embs, image_embs).to("cpu")  #节约显存
            final_scores.append(scores)
            if pbar is not None:
                pbar.set_postfix({"index": i, "count": pt_count})

        final_scores = torch.hstack(final_scores)
        return final_scores

    def get_relate_scores(self, queries_embs_arr, save_dir, device, pbar=None):
        pt_count = self.count_pt_files(save_dir)
        arr_count = len(queries_embs_arr)
        final_scores = [[] for _ in range(arr_count)]
        for i in range(pt_count):
            image_embs = torch.load(f"{save_dir}/data_{i}.pt").to(device)
            for j in range(arr_count):
                torch.cuda.empty_cache()
                scores = self.processor.score_multi_vector(queries_embs_arr[j].to(device), image_embs, device=device).to("cpu")  #节约显存
                final_scores[j].append(scores)
            dist.barrier()
            if pbar is not None:
                pbar.set_postfix({"index": i, "count": pt_count})
        for j in range(arr_count):
            final_scores[j] = torch.hstack(final_scores[j])
        return final_scores


    def get_relate_score_dist(self, queries_embs, save_dir, rank, pbar=None, postfix={}):
        """主线程聚合检索，将所有查询向量进行统一检索，因为文件是依次读取的，读取后执行全部评估效率高很多"""
        pt_count = self.count_pt_files(save_dir)
        world_size = dist.get_world_size()
        all_embs = [None] * world_size
        dist.all_gather_object(all_embs, queries_embs)  # 这个数据是自动按照rank顺序收集的，不用担心搞混

        all_final_scores = [[] for _ in range(world_size)]
        # final_scores = []
        if rank == 0:
            for i in range(pt_count):
                image_embs = torch.load(f"{save_dir}/data_{i}.pt").to(queries_embs.device)
                for index, queries_embs in enumerate(all_embs):
                    scores = self.processor.score_multi_vector(queries_embs, image_embs).to("cpu")  # 节约显存
                    all_final_scores[index].append(scores)
                if pbar is not None:
                    postfix["index"] = i
                    postfix["count"] = pt_count
                    pbar.set_postfix(postfix)

        dist.broadcast_object_list(all_final_scores, src=0)
        final_scores = torch.hstack(all_final_scores[rank])
        return final_scores

    def build_index_map(self, save_dir):
        """构建索引映射表"""
        pt_count = self.count_pt_files(save_dir)
        current_idx = 0
        index_map = [0]     #插入一个0在开头，方便处理
        for i in range(pt_count):
            # 加载文件获取向量行数（无需加载全部数据）
            image_embs = torch.load(f"{save_dir}/data_{i}.pt")
            index_map.append(current_idx + image_embs.shape[0])
            current_idx += image_embs.shape[0]
        return index_map

    def get_embs_list(self, save_dir, index_map, target_indices):
        """根据编号，把所有的向量汇集到一个数组中，因为数组大小不同，这种分别处理比较方便"""
        embs_list, cur_index = [], 0
        target_indices = sorted(target_indices)  # 排序以提高二分查找效率

        for k in target_indices:
            index = bisect.bisect_right(index_map, k)  # 找到第一个大于k的位置，这是一个从1开头的编号，因为第一个是0,不可能是第一个
            image_embs = torch.load(f"{save_dir}/data_{index - 1}.pt")
            embs_list.append(image_embs[k - index_map[index - 1], :, :].unsqueeze(0))    #读取对应向量
        return embs_list

    def get_embs_list_relate_score(self, queries_embs, embs_list):
        """为上述的embs_list计算相似度分数"""
        final_scores = []
        for embs in embs_list:
            scores = self.processor.score_multi_vector(queries_embs, embs).to("cpu")  #节约显存
            final_scores.append(scores)

        final_scores = torch.hstack(final_scores)
        return final_scores

    def build_arr_map(self, save_dir):
        """构建索引映射表"""
        pt_count = self.count_pt_files(save_dir)
        arr_map = []
        for i in range(pt_count):
            # 加载文件获取向量行数（无需加载全部数据）
            image_embs = torch.load(f"{save_dir}/data_{i}.pt")
            arr_map.append(image_embs)
        return arr_map

    def get_arr_map_relate_score(self, queries_embs, arr_map, pbar=None):
        """为上述的embs_list计算相似度分数"""
        final_scores = []
        for index, embs in enumerate(arr_map):
            scores = self.processor.score_multi_vector(queries_embs, embs).to("cpu")  #节约显存
            final_scores.append(scores)
            if pbar is not None:
                pbar.set_postfix({"index": index, "count": len(arr_map)})

        final_scores = torch.hstack(final_scores)
        return final_scores

    def get_arr_map_relate_score_dist(self, queries_embs, arr_map, rank, pbar=None, postfix={}):
        world_size = dist.get_world_size()
        all_embs = [None] * world_size
        dist.all_gather_object(all_embs, queries_embs)  # 这个数据是自动按照rank顺序收集的，不用担心搞混

        all_final_scores = [[]] * world_size
        # final_scores = []
        if rank == 0:
            for i, embs in enumerate(arr_map):
                embs.to(queries_embs.device)
                for index, queries_embs in enumerate(all_embs):
                    if len(queries_embs) == 0:
                        print("123")
                    scores = self.processor.score_multi_vector(queries_embs, embs).to("cpu")  # 节约显存
                    all_final_scores[index].append(scores)
                if pbar is not None:
                    postfix["index"] = i
                    postfix["count"] = len(arr_map)
                    pbar.set_postfix(postfix)

        dist.broadcast_object_list(all_final_scores)
        final_scores = torch.hstack(all_final_scores[rank])
        return final_scores



