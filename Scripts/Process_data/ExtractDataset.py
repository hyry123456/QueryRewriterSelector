import json
from datasets import Dataset, DatasetDict, load_dataset
from datasets import Image as ImageFeature
from datasets import Features, Value
from PIL import Image  # 正确的导入方式
import pandas as pd
from tqdm import tqdm
from datasets import load_from_disk
import os, re
import numpy as np

# 首先提取NQ数据集，这个数据集有对应的Pos回复，且pos中可能有多个有效数据，建议让概率高的部分都作为正样本。
# 真正的正样本可能不是第一个，甚至可能没有，因此建议让大于7（实际上7都偏小），最终率选出最终评估数据。

def process_nq():
    # 分阶段处理
    questions = []

    with open("datas/llm-embedder/qa/nq/train.json", 'r', encoding='utf-8') as f:
        for line in tqdm(f):
            data = json.loads(line)
            teacher_scores = np.array(data["teacher_scores"])

            pos_texts = data["pos"]
            pos_texts.extend(data["neg"])
            all_texts = np.array(pos_texts)

            pos_index = data["pos_index"]
            pos_index.extend(data["neg_index"])
            all_index = np.array(pos_index)

            # 创建布尔掩码来筛选数据
            _, first_positions = np.unique(all_index, return_index=True)
            mask = np.zeros(len(all_index), dtype=bool)
            mask[first_positions] = True  # 只标记首次出现的索引位置
            unique_scores = teacher_scores[mask]
            unique_indices = all_index[mask]
            unique_texts = all_texts[mask]

            mask = unique_scores > 8.0      #只选择大于8.0的作为正样本，可能有多个正样本
            new_indices = unique_indices[mask]
            new_scores = unique_scores[mask]
            new_texts = unique_texts[mask]
            if len(new_indices) == 0:   #没有目标，直接舍去
                continue

            questions.append({
                "id": len(questions),
                "target_indices": new_indices,
                "target_text": new_texts,
                "answers": data["answers"],
                "question": data["query"]
            })



    # 创建问题数据集
    questions_df = pd.DataFrame(questions)
    question_dataset = Dataset.from_pandas(questions_df)

    questions = []
    with open("datas/llm-embedder/qa/nq/test.json", 'r', encoding='utf-8') as f:
        for line in tqdm(f):
            data = json.loads(line)

            questions.append({
                "id": len(questions),
                "answers": data["answers"],
                "question": data["query"]
            })

    # 创建问题数据集
    questions_df_test = pd.DataFrame(questions)
    question_dataset_test = Dataset.from_pandas(questions_df_test)

    corpus = []
    with open("datas/llm-embedder/qa/nq/corpus.json", 'r', encoding='utf-8') as f:
        for line in tqdm(f):
            data = json.loads(line)

            corpus.append({
                "id": len(corpus),
                "text": data["title"] + " " + data["text"],
            })

    corpus_df_test = pd.DataFrame(corpus)
    corpus_dataset_test = Dataset.from_pandas(corpus_df_test)

    # 构建数据集字典
    final_dataset = DatasetDict({
        "train": question_dataset,
        "test": question_dataset_test,
        "corpus": corpus_dataset_test,
    })

    # 保存处理后的数据集
    final_dataset.save_to_disk("processed_datas/NQ")


def msmarco():
    # 分阶段处理
    corpus_map = {}
    corpus_records = []
    questions = []

    # 第一阶段：收集段落
    with open("datas/llm-embedder/qa/msmarco/corpus.json", 'r', encoding='utf-8') as f:
        for line in tqdm(f):
            data = json.loads(line)

            corpus_records.append({
                "doc_id": len(corpus_records),
                "doc":  data['text']
            })

    #遍历文件收集相关段落
    with open("datas/llm-embedder/qa/msmarco/train.json", 'r', encoding='utf-8') as f:
        for line in tqdm(f):
            data = json.loads(line)
            final_indices = np.array(data["pos_index"])

            questions.append({
                "id": len(questions),
                "target_indices": final_indices,
                "answers": data["answers"],
                "question": data["query"]
            })

    questions_test = []
    #遍历文件收集相关段落
    with open("datas/llm-embedder/qa/msmarco/dev.json", 'r', encoding='utf-8') as f:
        for line in tqdm(f):
            data = json.loads(line)
            final_indices = np.array(data["pos_index"])

            questions_test.append({
                "id": len(questions_test),
                "target_indices": final_indices,
                "answers": data["answers"],
                "question": data["query"]
            })


    # 第二阶段：分块创建数据集d
    def corpus_gen():
        for record in corpus_records:
            yield {
                "doc_id": record["doc_id"],
                "doc": record["doc"]
            }

    # 使用生成器创建图像数据集，这样可以节约内存因为是异步创建，创建好会自动存储在磁盘中
    corpus_dataset = Dataset.from_generator(
        corpus_gen,
        features=Features({
            "doc_id": Value("int64"),
            "doc": Value("string")
        }),
    )

    # 创建问题数据集
    questions_df = pd.DataFrame(questions)
    question_dataset = Dataset.from_pandas(questions_df)

    # 创建问题数据集
    questions_test_df = pd.DataFrame(questions_test)
    question_test_dataset = Dataset.from_pandas(questions_test_df)

    # 构建数据集字典
    final_dataset = DatasetDict({
        "questions": question_dataset,
        "corpus": corpus_dataset
    })

    # 保存处理后的数据集
    final_dataset.save_to_disk("processed_datas/msmarco/msmarco_Train")
    question_test_dataset.save_to_disk("processed_datas/msmarco/msmarco_Question_Test")


def vis_rag_arxiv_test():
    """将vis-rag的arxiv测试数据集提取为我需要的格式"""
    dict = load_from_disk("datas/VQA/VisRAG-Ret-Test-ArxivQA")
    corpus = dict["corpus"]
    qrels = dict["qrels"]
    queries = dict["queries"]
    corpus_id2index, query_id2corpus_id = {}, {}
    #首先存储corpus-id对图片行的映射
    for index, line in enumerate(corpus):
        corpus_id2index[line["corpus-id"]] = index
    for index, line in enumerate(qrels):
        query_id2corpus_id[line["query-id"]] = line["corpus-id"]

    data, questions, image_records = [], [], []
    for index, line in enumerate(queries):
        corpus_id = query_id2corpus_id[line["query-id"]]
        questions.append({
            "id": index,
            "question": line['query'],
            "image_id": corpus_id2index[corpus_id]
        })

    # 第二阶段：分块创建数据集d
    def image_gen():
        for index, line in enumerate(corpus):
            yield {
                "image_id": index,
                "image": line["image"]  # 存储原始二进制数据
            }

    image_dataset = Dataset.from_generator(
        image_gen,
        features=Features({
            "image_id": Value("int64"),
            "image": ImageFeature()
        }),
    )
    # 创建问题数据集
    questions_df = pd.DataFrame(questions)
    question_dataset = Dataset.from_pandas(questions_df)

    # 构建数据集字典
    final_dataset = DatasetDict({
        "questions": question_dataset,
        "images": image_dataset
    })
    final_dataset.save_to_disk("processed_datas/VisRAG_Test/VisRAG_Arxiv_Test")


def vis_rag_chart_test():
    """将vis-rag的arxiv测试数据集提取为我需要的格式"""
    dict = load_from_disk("datas/VQA/VisRAG-Ret-Test-ChartQA")
    corpus = dict["corpus"]
    qrels = dict["qrels"]
    queries = dict["queries"]
    corpus_id2index, query_id2corpus_id = {}, {}
    #首先存储corpus-id对图片行的映射
    for index, line in enumerate(corpus):
        corpus_id2index[line["corpus-id"]] = index
    for index, line in enumerate(qrels):
        query_id2corpus_id[line["query-id"]] = line["corpus-id"]

    data, questions, image_records = [], [], []
    for index, line in enumerate(queries):
        corpus_id = query_id2corpus_id[line["query-id"]]
        questions.append({
            "id": index,
            "question": line['query'],
            "image_id": corpus_id2index[corpus_id]
        })

    # 第二阶段：分块创建数据集d
    def image_gen():
        for index, line in enumerate(corpus):
            yield {
                "image_id": index,
                "image": line["image"]  # 存储原始二进制数据
            }

    image_dataset = Dataset.from_generator(
        image_gen,
        features=Features({
            "image_id": Value("int64"),
            "image": ImageFeature()
        }),
    )
    # 创建问题数据集
    questions_df = pd.DataFrame(questions)
    question_dataset = Dataset.from_pandas(questions_df)

    # 构建数据集字典
    final_dataset = DatasetDict({
        "questions": question_dataset,
        "images": image_dataset
    })
    final_dataset.save_to_disk("processed_datas/VisRAG_Test/VisRAG_ChartTest")


def vis_rag_info_test():
    """将vis-rag的arxiv测试数据集提取为我需要的格式"""
    dict = load_from_disk("datas/VQA/VisRAG-Ret-Test-InfoVQA")
    corpus = dict["corpus"]
    qrels = dict["qrels"]
    queries = dict["queries"]
    corpus_id2index, query_id2corpus_id = {}, {}
    #首先存储corpus-id对图片行的映射
    for index, line in enumerate(corpus):
        corpus_id2index[line["corpus-id"]] = index
    for index, line in enumerate(qrels):
        query_id2corpus_id[line["query-id"]] = line["corpus-id"]

    data, questions, image_records = [], [], []
    for index, line in enumerate(queries):
        corpus_id = query_id2corpus_id[line["query-id"]]
        questions.append({
            "id": index,
            "question": line['query'],
            "image_id": corpus_id2index[corpus_id]
        })

    # 第二阶段：分块创建数据集d
    def image_gen():
        for index, line in enumerate(corpus):
            yield {
                "image_id": index,
                "image": line["image"]  # 存储原始二进制数据
            }

    image_dataset = Dataset.from_generator(
        image_gen,
        features=Features({
            "image_id": Value("int64"),
            "image": ImageFeature()
        }),
    )
    # 创建问题数据集
    questions_df = pd.DataFrame(questions)
    question_dataset = Dataset.from_pandas(questions_df)

    # 构建数据集字典
    final_dataset = DatasetDict({
        "questions": question_dataset,
        "images": image_dataset
    })
    final_dataset.save_to_disk("processed_datas/VisRAG_Test/VisRAG_InfoVQA_Test")


def vis_rag_doc_test():
    """将vis-rag的arxiv测试数据集提取为我需要的格式"""
    dict = load_from_disk("datas/VQA/VisRAG-Ret-Test-DocVQA")
    corpus = dict["corpus"]
    qrels = dict["qrels"]
    queries = dict["queries"]
    corpus_id2index, query_id2corpus_id = {}, {}
    #首先存储corpus-id对图片行的映射
    for index, line in enumerate(corpus):
        corpus_id2index[line["corpus-id"]] = index
    for index, line in enumerate(qrels):
        query_id2corpus_id[line["query-id"]] = line["corpus-id"]

    data, questions, image_records = [], [], []
    for index, line in enumerate(queries):
        corpus_id = query_id2corpus_id[line["query-id"]]
        questions.append({
            "id": index,
            "question": line['query'],
            "image_id": corpus_id2index[corpus_id]
        })

    # 第二阶段：分块创建数据集d
    def image_gen():
        for index, line in enumerate(corpus):
            yield {
                "image_id": index,
                "image": line["image"]  # 存储原始二进制数据
            }

    image_dataset = Dataset.from_generator(
        image_gen,
        features=Features({
            "image_id": Value("int64"),
            "image": ImageFeature()
        }),
    )
    # 创建问题数据集
    questions_df = pd.DataFrame(questions)
    question_dataset = Dataset.from_pandas(questions_df)

    # 构建数据集字典
    final_dataset = DatasetDict({
        "questions": question_dataset,
        "images": image_dataset
    })
    final_dataset.save_to_disk("processed_datas/VisRAG_Test/VisRAG_DocVQA_Test")


def vis_rag_slide_test():
    """将vis-rag的arxiv测试数据集提取为我需要的格式"""
    dict = load_from_disk("datas/VQA/VisRAG-Ret-Test-SlideVQA")
    corpus = dict["corpus"]
    qrels = dict["qrels"]
    queries = dict["queries"]
    corpus_id2index, query_id2corpus_id = {}, {}
    #首先存储corpus-id对图片行的映射
    for index, line in enumerate(corpus):
        corpus_id2index[line["corpus-id"]] = index
    for index, line in enumerate(qrels):
        query_id2corpus_id[line["query-id"]] = line["corpus-id"]

    data, questions, image_records = [], [], []
    for index, line in enumerate(queries):
        corpus_id = query_id2corpus_id[line["query-id"]]
        questions.append({
            "id": index,
            "question": line['query'],
            "image_id": corpus_id2index[corpus_id]
        })

    # 第二阶段：分块创建数据集d
    def image_gen():
        for index, line in enumerate(corpus):
            yield {
                "image_id": index,
                "image": line["image"]  # 存储原始二进制数据
            }

    image_dataset = Dataset.from_generator(
        image_gen,
        features=Features({
            "image_id": Value("int64"),
            "image": ImageFeature()
        }),
    )
    # 创建问题数据集
    questions_df = pd.DataFrame(questions)
    question_dataset = Dataset.from_pandas(questions_df)

    # 构建数据集字典
    final_dataset = DatasetDict({
        "questions": question_dataset,
        "images": image_dataset
    })
    final_dataset.save_to_disk("processed_datas/VisRAG_Test/VisRAG_SlideVQA_Test")


def vis_rag_plot_test():
    """将vis-rag的arxiv测试数据集提取为我需要的格式"""
    dict = load_from_disk("datas/VQA/VisRAG-Ret-Test-PlotQA")
    corpus = dict["corpus"]
    qrels = dict["qrels"]
    queries = dict["queries"]
    corpus_id2index, query_id2corpus_id = {}, {}
    #首先存储corpus-id对图片行的映射
    for index, line in enumerate(corpus):
        corpus_id2index[line["corpus-id"]] = index
    for index, line in enumerate(qrels):
        query_id2corpus_id[line["query-id"]] = line["corpus-id"]

    data, questions, image_records = [], [], []
    for index, line in enumerate(queries):
        corpus_id = query_id2corpus_id[line["query-id"]]
        questions.append({
            "id": index,
            "question": line['query'],
            "image_id": corpus_id2index[corpus_id]
        })

    # 第二阶段：分块创建数据集d
    def image_gen():
        for index, line in enumerate(corpus):
            yield {
                "image_id": index,
                "image": line["image"]  # 存储原始二进制数据
            }

    image_dataset = Dataset.from_generator(
        image_gen,
        features=Features({
            "image_id": Value("int64"),
            "image": ImageFeature()
        }),
    )
    # 创建问题数据集
    questions_df = pd.DataFrame(questions)
    question_dataset = Dataset.from_pandas(questions_df)

    # 构建数据集字典
    final_dataset = DatasetDict({
        "questions": question_dataset,
        "images": image_dataset
    })
    final_dataset.save_to_disk("processed_datas/VisRAG_Test/VisRAG_PlotQA_Test")


def arxiv_qa():
    # 分阶段处理
    image_dict = {}
    image_records = []
    questions = []

    # 第一阶段：收集元数据
    with open("datas/VQA/ArxivQA/arxivqa.jsonl", 'r', encoding='utf-8') as f:
        for line in tqdm(f):
            data = json.loads(line)
            img_path = data['image']

            # 记录唯一图片路径
            if img_path not in image_dict:
                image_dict[img_path] = len(image_dict)
                image_records.append({
                    "image_path": img_path,
                    "image_id": image_dict[img_path]
                })

            # 记录问题元数据
            questions.append({
                "id": len(questions),
                "question": data['question'],
                "options": data['options'],
                "image_id": image_dict[img_path]
            })

    # 第二阶段：分块创建数据集d
    def image_gen():
        for record in image_records:
            with open(record["image_path"], 'rb') as f:
                img_bytes = f.read()  # 直接读取原始字节
            yield {
                "image_id": record["image_id"],
                "image": img_bytes  # 存储原始二进制数据
            }

    # 使用生成器创建图像数据集，这样可以节约内存因为是异步创建，创建好会自动存储在磁盘中
    image_dataset = Dataset.from_generator(
        image_gen,
        features=Features({
            "image_id": Value("int64"),
            "image": ImageFeature()
        }),
    )

    # 创建问题数据集
    questions_df = pd.DataFrame(questions)
    question_dataset = Dataset.from_pandas(questions_df)

    # 构建数据集字典
    final_dataset = DatasetDict({
        "questions": question_dataset,
        "images": image_dataset
    })

    # 保存处理后的数据集
    final_dataset.save_to_disk("processed_datas/ArxivQA")


def plot_qa():
    data, questions, image_records = [], [], []
    image_dict = {}

    def save_data(image_path):
        for line in data:
            image_name = image_path + str(line["image_index"]) + ".png"
            # 记录唯一图片路径
            if image_name not in image_dict:
                image_dict[image_name] = len(image_dict)
                image_records.append({
                    "image_path": image_name,
                    "image_id": image_dict[image_name]
                })
            image_id = image_dict[image_name]
            questions.append({
                "id": len(questions),
                "question": line['question_string'],
                "image_id": image_id
            })

    # 第二阶段：分块创建数据集d
    def image_gen():
        for record in image_records:
            with open(record["image_path"], 'rb') as f:
                img_bytes = f.read()  # 直接读取原始字节
            yield {
                "image_id": record["image_id"],
                "image": img_bytes  # 存储原始二进制数据
            }

    #train
    with open('datas/VQA/PlotVQA/Train-qa_pairs_V1.json', 'r', encoding='utf-8') as f:
        data.extend(json.load(f)["qa_pairs"])
    save_data("datas/VQA/PlotVQA/Train-png/")
    data.clear()

    #test
    with open('datas/VQA/PlotVQA/Test-qa_pairs_V1.json', 'r', encoding='utf-8') as f:
        data.extend(json.load(f)["qa_pairs"])
    save_data("datas/VQA/PlotVQA/Test-png/")
    data.clear()

    #val
    with open('datas/VQA/PlotVQA/Validation-qa_pairs_V1.json', 'r', encoding='utf-8') as f:
        data.extend(json.load(f)["qa_pairs"])
    save_data("datas/VQA/PlotVQA/Validation-png/")
    data.clear()


    # 使用生成器创建图像数据集，这样可以节约内存因为是异步创建，创建好会自动存储在磁盘中
    image_dataset = Dataset.from_generator(
        image_gen,
        features=Features({
            "image_id": Value("int64"),
            "image": ImageFeature()
        }),
    )

    # 创建问题数据集
    questions_df = pd.DataFrame(questions)
    question_dataset = Dataset.from_pandas(questions_df)

    # 构建数据集字典
    final_dataset = DatasetDict({
        "questions": question_dataset,
        "images": image_dataset
    })
    final_dataset.save_to_disk("processed_datas/PlotVQA")


def chart_qa():
    data, questions, image_records = [], [], []
    image_dict = {}

    def save_data(image_path):
        for line in data:
            # 记录唯一图片路径
            if line["imgname"] not in image_dict:
                image_dict[line["imgname"]] = len(image_dict)
                image_records.append({
                    "image_path": image_path + line["imgname"],
                    "image_id": image_dict[line["imgname"]]
                })
            image_id = image_dict[line["imgname"]]
            questions.append({
                "id": len(questions),
                "question": line['query'],
                "image_id": image_id
            })

    # 第二阶段：分块创建数据集d
    def image_gen():
        for record in image_records:
            with open(record["image_path"], 'rb') as f:
                img_bytes = f.read()  # 直接读取原始字节
            yield {
                "image_id": record["image_id"],
                "image": img_bytes  # 存储原始二进制数据
            }

    #train
    with open('datas/VQA/ChartQA/train/train_augmented.json', 'r', encoding='utf-8') as f:
        data.extend(json.load(f))
    with open('datas/VQA/ChartQA/train/train_human.json', 'r', encoding='utf-8') as f:
        data.extend(json.load(f))
    save_data("datas/VQA/ChartQA/train/png/")
    data.clear()

    #test
    with open('datas/VQA/ChartQA/test/test_augmented.json', 'r', encoding='utf-8') as f:
        data.extend(json.load(f))
    with open('datas/VQA/ChartQA/test/test_human.json', 'r', encoding='utf-8') as f:
        data.extend(json.load(f))
    save_data("datas/VQA/ChartQA/test/png/")
    data.clear()

    #val
    with open('datas/VQA/ChartQA/val/val_augmented.json', 'r', encoding='utf-8') as f:
        data.extend(json.load(f))
    with open('datas/VQA/ChartQA/val/val_human.json', 'r', encoding='utf-8') as f:
        data.extend(json.load(f))
    save_data("datas/VQA/ChartQA/val/png/")
    data.clear()

    # 使用生成器创建图像数据集，这样可以节约内存因为是异步创建，创建好会自动存储在磁盘中
    image_dataset = Dataset.from_generator(
        image_gen,
        features=Features({
            "image_id": Value("int64"),
            "image": ImageFeature()
        }),
    )

    # 创建问题数据集
    questions_df = pd.DataFrame(questions)
    question_dataset = Dataset.from_pandas(questions_df)

    # 构建数据集字典
    final_dataset = DatasetDict({
        "questions": question_dataset,
        "images": image_dataset
    })
    final_dataset.save_to_disk("processed_datas/ChartQA")


def info_qa():
    data, questions, image_records = [], [], []
    image_dict = {}

    def add_data(f):
        tem = json.load(f)
        for line in tem['data']:

            if line['image_local_name'] not in image_dict:
                image_dict[line['image_local_name']] = len(image_dict)
                image_records.append({
                    "image_path": "datas/VQA/InfoVQA/Images/" + line['image_local_name'],
                    "image_id": image_dict[line['image_local_name']]
                })
            image_id = image_dict[line['image_local_name']]

            questions.append({
                "id": len(questions),
                "question": line['question'],
                "image_id": image_id
            })
    # 第二阶段：分块创建数据集d
    def image_gen():
        for record in image_records:
            with open(record["image_path"], 'rb') as f:
                img_bytes = f.read()  # 直接读取原始字节
            yield {
                "image_id": record["image_id"],
                "image": img_bytes  # 存储原始二进制数据
            }

    with open("datas/VQA/InfoVQA/infographicsVQA_test_v1.0.json", 'r', encoding='utf-8') as f:
        add_data(f)

    with open("datas/VQA/InfoVQA/infographicsVQA_train_v1.0.json", 'r', encoding='utf-8') as f:
        add_data(f)

    with open("datas/VQA/InfoVQA/infographicsVQA_val_v1.0_withQT.json", 'r', encoding='utf-8') as f:
        add_data(f)

    # 使用生成器创建图像数据集，这样可以节约内存因为是异步创建，创建好会自动存储在磁盘中
    image_dataset = Dataset.from_generator(
        image_gen,
        features=Features({
            "image_id": Value("int64"),
            "image": ImageFeature()
        }),
    )

    # 创建问题数据集
    questions_df = pd.DataFrame(questions)
    question_dataset = Dataset.from_pandas(questions_df)

    print(f"问题长度 {len(question_dataset)} 图片长度{len(image_dataset)}")
    # 构建数据集字典
    final_dataset = DatasetDict({
        "questions": question_dataset,
        "images": image_dataset
    })
    final_dataset.save_to_disk("processed_datas/InfoVQA")


def mp_doc_qa():
    """这个是错误的"""
    data, questions, image_records = [], [], []
    image_dict = {}

    def add_data(f):
        tem = json.load(f)
        for line in tqdm(tem['data']):
            for page in line["page_ids"]:
                if page not in image_dict:
                    image_dict[page] = len(image_dict)
                    image_records.append({
                        "image_path": "datas/VQA/MP-DocVQA/images/" + page + ".jpg",
                        "image_id": image_dict[page]
                    })
            image_id = line['page_ids'][line["answer_page_idx"]]
            questions.append({
                "id": len(questions),
                "question": line['question'],
                "image_id": image_dict[image_id]
            })
    # 第二阶段：分块创建数据集d
    def image_gen():
        for record in image_records:
            with open(record["image_path"], 'rb') as f:
                img_bytes = f.read()  # 直接读取原始字节
            yield {
                "image_id": record["image_id"],
                "image": img_bytes  # 存储原始二进制数据
            }

    """由于MP DocVQA包含部分单文档可以回复的数据，因此我们只提取出这些数据"""
    with open("datas/VQA/MP-DocVQA/train.json", 'r', encoding='utf-8') as f:
        add_data(f)

    #test没有答案，不要
    # with open("datas/NewVLM/MP-DocVQA/test.json", 'r', encoding='utf-8') as f:
    #     add_data(f)

    with open("datas/VQA/MP-DocVQA/val.json", 'r', encoding='utf-8') as f:
        add_data(f)

    # 使用生成器创建图像数据集，这样可以节约内存因为是异步创建，创建好会自动存储在磁盘中
    image_dataset = Dataset.from_generator(
        image_gen,
        features=Features({
            "image_id": Value("int64"),
            "image": ImageFeature()
        }),
    )

    # 创建问题数据集
    questions_df = pd.DataFrame(questions)
    question_dataset = Dataset.from_pandas(questions_df)
    print(f"问题长度 {len(question_dataset)} 图片长度{len(image_dataset)}")

    # 构建数据集字典
    final_dataset = DatasetDict({
        "questions": question_dataset,
        "images": image_dataset
    })
    final_dataset.save_to_disk("processed_datas/MP_DocQA")


def slideVQA():
    train = load_dataset("datas/VQA/SlideVQA/train")["train"]
    test = load_dataset("datas/VQA/SlideVQA/test")["test"]
    val = load_dataset("datas/VQA/SlideVQA/val")["validation"]

    data, questions, image_records = [], [], []
    image_dict = {}

    def get_data(dataset):
        for line in tqdm(dataset):
            # 只存储能用的部分图片
            if (len(line["evidence_pages"]) == 1):
                page = line["evidence_pages"][0]
                image_name = line["deck_name"] + f"page_{page}"
                if image_name not in image_dict:
                    image_dict[image_name] = len(image_dict)
                    image_records.append({
                        "image": line[f"page_{page}"],
                        "image_id": image_dict[image_name]
                    })
                image_id = image_dict[image_name]
                questions.append({
                    "id": len(questions),
                    "question": line['question'],
                    "image_id": image_id
                })

    # 第二阶段：分块创建数据集d
    def image_gen():
        for record in image_records:
            yield {
                "image_id": record["image_id"],
                "image": record["image"]  # 存储原始二进制数据
            }

    get_data(train)
    get_data(test)
    get_data(val)

    image_dataset = Dataset.from_generator(
        image_gen,
        features=Features({
            "image_id": Value("int64"),
            "image": ImageFeature()
        }),
    )

    # 创建问题数据集
    questions_df = pd.DataFrame(questions)
    question_dataset = Dataset.from_pandas(questions_df)

    # 构建数据集字典
    final_dataset = DatasetDict({
        "questions": question_dataset,
        "images": image_dataset
    })
    final_dataset.save_to_disk("processed_datas/SlideVQA")


def colpail_qa():
    ds = load_dataset("datas/vidore/tatdqa_test", split="test")
    data, questions, image_records = [], [], []
    image_dict = {}
    for index, line in enumerate(ds):
        # 只存储能用的部分图片
        image_name = line["image_filename"]
        # image_name = line["deck_name"] + f"page_{page}"
        if image_name not in image_dict:
            image_dict[image_name] = len(image_dict)
            image_records.append({
                "image_index": index,
                "image_id": len(image_records)
            })
        image_id = image_dict[image_name]
        questions.append({
            "id": len(questions),
            "question": line['query'],
            "image_id": image_id
        })

    # 第二阶段：分块创建数据集d
    def image_gen():
        for record in image_records:
            yield {
                "image_id": record["image_id"],
                "image": ds[record["image_index"]]["image"]  # 存储原始二进制数据
            }

    image_dataset = Dataset.from_generator(
        image_gen,
        features=Features({
            "image_id": Value("int64"),
            "image": ImageFeature()
        }),
    )
    # 创建问题数据集
    questions_df = pd.DataFrame(questions)
    question_dataset = Dataset.from_pandas(questions_df)

    # 构建数据集字典
    final_dataset = DatasetDict({
        "questions": question_dataset,
        "images": image_dataset
    })
    final_dataset.save_to_disk("processed_datas/Colpail_Test/tatdqa_test")

if __name__ == '__main__':
    colpail_qa()