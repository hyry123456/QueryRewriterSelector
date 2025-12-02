#一些杂七杂八的处理都在这里
from datasets import load_from_disk, DatasetDict, Dataset
from Scripts.Libs.MyImproveArguments import load_arguments, load_process_arguments
from Scripts.Libs.Tools import PartitionSampler, gather_objects, encode
import numpy as np
import torch.distributed as dist
import faiss, torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.multiprocessing as mp
from transformers import AutoModel, AutoTokenizer, AutoProcessor

from FlagEmbedding import FlagModel
from transformers.utils.import_utils import is_flash_attn_2_available
from Scripts.Libs.Tools import Jsonl_Saver, check_gpu_architecture
from Scripts.Libs.colpail_tools import colpail_tools, eval_images_collator, colpail_encode_processed
from datasets import Features, Value
import pandas as pd
from datasets import Image as ImageFeature
import math, random
from colpali_engine.models import ColPali
import gc
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, BitsAndBytesConfig, AutoModel
from torch.utils.data import DataLoader, DistributedSampler
from Scripts.Libs.Train_Libs import extract_query, extract_query_info, extract_info
from Scripts.Libs.MyColpaliProcessor import ColPaliProcessor

def doc_collator(batch):
    doces = [i["text"] for i in batch]
    doc_ids = [i["id"] for i in batch]
    return doces, doc_ids


def embedding_bge(rank, world_size, args):
    """编码Colpail模型。因为这个模型比较特殊，因此单独处理编码器"""

    dist.init_process_group(
        backend='gloo',
        init_method='tcp://127.0.0.1:23456',
        rank=rank,
        world_size=world_size
    )
    print(rank)
    model = FlagModel('models/bge-base-en-v1.5',
                      query_instruction_for_retrieval="Represent this sentence for searching relevant passages: ",
                      use_fp16=True,
                      attn_implementation="flash_attention_2" if
                      is_flash_attn_2_available() and check_gpu_architecture() else None,
                      devices=f"cuda:{rank}")  # Setting use_fp16 to True speeds up computation with a slight performance degradation

    corpus_ds = load_from_disk(args.dataset_path)
    # 使用我的采样器，这样最后直接合并就可以了
    corpus_sampler = PartitionSampler(dataset_size=len(corpus_ds), part_num=rank + 1,
                                           total_parts=world_size, shuffle=False)

    # 创建验证数据加载器
    corpus_dl = DataLoader(
        corpus_ds,
        batch_size=512,
        sampler=corpus_sampler,
        num_workers=2,
        pin_memory=True,
        collate_fn=doc_collator
    )
    if rank == 0:
        pbar = tqdm(total=len(corpus_dl), desc="Training", dynamic_ncols=True)
        print(f"总共数据量 {len(corpus_dl)}")
    else:
        pbar = None
    all_emb = []
    print(f"rank {rank} len {len(corpus_dl)}")
    with torch.no_grad():
        for index, batch in enumerate(corpus_dl):
            corpus, ids = batch
            corpus_emb = model.encode_corpus(corpus, convert_to_numpy=True, batch_size=1024)
            all_emb.append(corpus_emb)
            dist.barrier()
            if rank == 0:
                pbar.update(1)

    print("完成编码")

    all_emb = gather_objects(all_emb)
    if rank == 0:
        embs = np.vstack(all_emb)  # arrays_list 同上
        print(f"最终形状为 {embs.shape}")
        np.save(args.out_path, embs)
        print("完成")
    else:
        all_emb = None


def vis_rag_collator(batch):
    images = [i['image'].convert("RGB") for i in batch]
    return images


def embedding_vis_rag(rank, world_size, args):
    """编码Colpail模型。因为这个模型比较特殊，因此单独处理编码器"""

    dist.init_process_group(
        backend='gloo',
        init_method='tcp://127.0.0.1:23456',
        rank=rank,
        world_size=world_size
    )
    print(rank)
    model_name_or_path = "models/VisRAG"
    rag_tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    rag_model = AutoModel.from_pretrained(model_name_or_path, torch_dtype=torch.bfloat16, trust_remote_code=True,
                                      attn_implementation="flash_attention_2" if is_flash_attn_2_available() and check_gpu_architecture() else None,
                                      ).to(f"cuda:{rank}")

    image_ds = load_from_disk(args.dataset_path)
    # 使用我的采样器，这样最后直接合并就可以了
    images_sampler = PartitionSampler(dataset_size=len(image_ds), part_num=rank + 1,
                                           total_parts=world_size, shuffle=False)

    # 创建验证数据加载器
    images_dl = DataLoader(
        image_ds,
        batch_size=16,
        sampler=images_sampler,
        num_workers=0,
        pin_memory=False,
        collate_fn=vis_rag_collator
    )
    if rank == 0:
        pbar = tqdm(total=len(images_dl), desc="Training", dynamic_ncols=True)
        print(f"总共数据量 {len(image_ds)}")
    else:
        pbar = None
    all_emb = []
    print(f"rank {rank} len {len(images_dl)}")
    with torch.no_grad():
        for index, images in enumerate(images_dl):
            emb = encode(images, rag_tokenizer, rag_model, batch_size=16)
            all_emb.append(emb)
            dist.barrier()
            if rank == 0:
                pbar.update(1)

    print("完成编码")

    all_emb = gather_objects(all_emb)
    if rank == 0:
        embs = np.vstack(all_emb)  # arrays_list 同上
        np.save(args.out_path, embs)
        print("完成")
    else:
        all_emb = None


def embedding_colpail(rank, world_size, args, device_map):
    """编码Colpail模型。因为这个模型比较特殊，因此单独处理编码器"""

    dist.init_process_group(
        backend='gloo',
        init_method='tcp://127.0.0.1:23456',
        rank=rank,
        world_size=world_size
    )
    device = device_map[rank]
    print(rank)
    model_name = "models/Colpail-base/lora"

    rag_model = ColPali.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map=f"cuda:{device}",  # or "mps" if on Apple Silicon
    ).eval()
    # rag_model.load_adapter(model_name)
    rag_processor = ColPaliProcessor.from_pretrained(model_name)

    image_ds = load_from_disk(args.dataset_path)
    # 使用我的采样器，这样最后直接合并就可以了
    images_sampler = PartitionSampler(dataset_size=len(image_ds), part_num=rank + 1,
                                           total_parts=world_size, shuffle=False)

    ctool = colpail_tools(rag_processor)


    # 创建验证数据加载器
    images_dl = DataLoader(
        image_ds,
        batch_size=240,
        sampler=images_sampler,
        num_workers=1,
        collate_fn=eval_images_collator(rag_processor)
    )
    if rank == 0:
        pbar = tqdm(total=len(images_dl), desc="Training", dynamic_ncols=True)
        print(f"总共数据量 {len(image_ds)}")
    else:
        pbar = None
    begin_index = ctool.get_begin_index(len(images_dl), rank)
    with torch.no_grad():
        for index, batch in enumerate(images_dl):
            images, ids = batch
            torch.cuda.empty_cache()
            if rank == 0:
                pbar.set_postfix({"index": index})
            all_batch = rag_processor.process_images(images)
            emb = colpail_encode_processed(all_batch, rag_model, pbar=pbar, batch_size=24)
            ctool.save_one_datas(emb, args.out_path, begin_index + index)
            all_batch = None
            torch.cuda.empty_cache()
            dist.barrier()
            gc.collect()  # 手动回收内存
            if rank == 0:
                pbar.update(1)



def split_test(args):
    data_dict = load_from_disk(args.dataset_path)
    questions = data_dict["questions"]

    split_dataset = questions.train_test_split(
        test_size=args.test_ratio,
        seed=42  # 固定随机种子
    )
    questions_train = split_dataset["train"]
    questions_test = split_dataset["test"]

    print(f"训练集大小 {len(questions_train)} 测试集大小 {len(questions_test)}")
    #只构建问题
    questions_train = questions_train.remove_columns("id")
    questions_train = questions_train.add_column("id", range(len(questions_train)))
    questions_train.save_to_disk(args.dataset_path + "-Question-Train")

    questions_test = questions_test.remove_columns("id")
    questions_test = questions_test.add_column("id", range(len(questions_test)))
    questions_test.save_to_disk(args.dataset_path + "-Question-Test")


def split_train_test(args):
    data_dict = load_from_disk(args.dataset_path)
    questions = data_dict["questions"]
    images = data_dict["images"]

    split_dataset = questions.train_test_split(
        test_size=args.test_ratio,
        seed=42  # 固定随机种子
    )
    questions_train = split_dataset["train"]
    questions_test = split_dataset["test"]

    print(f"训练集大小 {len(questions_train)} 测试集大小 {len(questions_test)}")

    questions_train = questions_train.remove_columns("id")
    questions_train = questions_train.add_column("id", range(len(questions_train)))
    questions_train.save_to_disk(args.dataset_path + "-Question-Train")

    #test需要构建一个小型的图片数据集
    questions_test = questions_test.remove_columns("id")
    questions_test = questions_test.add_column("id", range(len(questions_test)))

    small_image_target_id, image_records, question_records = [], [], []
    image_dict = {}
    for index, line in enumerate(questions_test):
        if line["image_id"] not in image_dict:      #只保存用到的Image
            image_dict[line["image_id"]] = len(image_records)
            image_records.append({
                "image": line["image_id"],
                "image_id": len(image_records)
            })
        # small_image_target_id.append(image_dict[line["image_id"]])
        question_records.append(({
            "id": line["id"],
            "question": line["question"],
            "area": "None" if line.get("area") is None else line.get("area"),
            "image_id": image_dict[line["image_id"]],
            "all_images_id": line["image_id"]
        }))

    questions_df = pd.DataFrame(question_records)
    questions_test = Dataset.from_pandas(questions_df)

    # 第二阶段：分块创建数据集d
    def image_gen():
        for record in image_records:
            yield {
                "image_id": record["image_id"],
                "image": images[record["image"]]["image"]  # 存储原始二进制数据
            }

    # 使用生成器创建图像数据集，这样可以节约内存因为是异步创建，创建好会自动存储在磁盘中
    image_dataset = Dataset.from_generator(
        image_gen,
        features=Features({
            "image_id": Value("int64"),
            "image": ImageFeature()
        }),
    )

    # 构建数据集字典
    final_dataset = DatasetDict({
        "questions": questions_test,
        "images": image_dataset
    })

    # 保存处理后的数据集
    final_dataset.save_to_disk(args.dataset_path + "-Test")


def choose_images(args):
    data_dict = load_from_disk(args.dataset_path)
    questions = data_dict["questions"]
    images = data_dict["images"]

    # 计算目标图片数量（至少80%）
    target_image_count = math.ceil(args.test_ratio * len(images))  # [2](@ref)
    print(f"问题大小 {len(questions)} 目标图片大小 {target_image_count}")


    #test需要构建一个小型的图片数据集
    questions = questions.remove_columns("id")
    questions = questions.add_column("id", range(len(questions)))

    small_image_target_id, image_records, question_records = [], [], []
    image_dict = {}
    for index, line in enumerate(questions):
        if line["image_id"] not in image_dict:      #只保存用到的Image
            image_dict[line["image_id"]] = len(image_records)
            image_records.append({
                "image": line["image_id"],
                "image_id": len(image_records)
            })
        # small_image_target_id.append(image_dict[line["image_id"]])
        question_records.append(({
            "id": line["id"],
            "question": line["question"],
            "area": "None" if line.get("area") is None else line.get("area"),
            "image_id": image_dict[line["image_id"]],
            "all_images_id": line["image_id"]
        }))

    # === 新增关键部分：补充额外图片 ===
    current_count = len(image_records)
    if current_count < target_image_count:
        need_count = target_image_count - current_count

        # 获取所有图片ID并排除已选图片
        all_image_ids = images['image_id']
        remaining_ids = [img_id for img_id in all_image_ids
                         if img_id not in image_dict]  # [1,2](@ref)

        # 随机选择所需数量的额外图片
        additional_ids = random.sample(remaining_ids, min(need_count, len(remaining_ids)))

        # 添加到图片记录
        for img_id in additional_ids:
            new_id = len(image_records)
            image_dict[img_id] = new_id
            image_records.append({
                "image": img_id,
                "image_id": new_id
            })

    questions_df = pd.DataFrame(question_records)
    questions_test = Dataset.from_pandas(questions_df)

    # 第二阶段：分块创建数据集d
    def image_gen():
        for record in image_records:
            yield {
                "image_id": record["image_id"],
                "image": images[record["image"]]["image"]  # 存储原始二进制数据
            }

    # 使用生成器创建图像数据集，这样可以节约内存因为是异步创建，创建好会自动存储在磁盘中
    image_dataset = Dataset.from_generator(
        image_gen,
        features=Features({
            "image_id": Value("int64"),
            "image": ImageFeature()
        }),
    )

    # 构建数据集字典
    final_dataset = DatasetDict({
        "questions": questions_test,
        "images": image_dataset
    })

    # 保存处理后的数据集
    final_dataset.save_to_disk(args.dataset_path + "-Choose_Image")


if __name__ == '__main__':
    args = load_arguments([load_process_arguments])
    if args.compute_fun == "embedding_bge":
        world_size = 4
        mp.spawn(embedding_bge, args=(world_size, args), nprocs=world_size, join=True)
        # embedding_bge(0, 1, args)

    if args.compute_fun == "split_test":
        world_size = 1
        # mp.spawn(embedding_BGE, args=(world_size, args), nprocs=world_size, join=True)
        split_test(args)

    if args.compute_fun == "embedding_vis_rag":
        world_size = 3
        mp.spawn(embedding_vis_rag, args=(world_size, args), nprocs=world_size, join=True)

    if args.compute_fun == "split_train_test":
        split_train_test(args)

    if args.compute_fun == "choose_images":
        choose_images(args)

    if args.compute_fun == "embedding_colpail":
        world_size = 2
        mp.spawn(embedding_colpail, args=(world_size, args, [0, 1, 2]), nprocs=world_size, join=True)
        # embedding_colpail(0, 1, args, [0])

