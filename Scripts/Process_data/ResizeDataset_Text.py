#重新设置数据集大小，标准化质量
from datasets import load_from_disk, DatasetDict, Dataset
import random
from datasets import Features, Value
import pandas as pd
# from datasets import Image as ImageFeature

data_dict = load_from_disk("processed_datas/NQ")
questions = data_dict["train"]
corpus = data_dict["corpus"]

target_corpus_count, target_query_count = 10000000, 45000

shuffled_dataset = questions.shuffle(seed=42)  # 先打乱顺序
random_sample = shuffled_dataset.select(range(target_query_count))  # 再选择前1000个

corpus_records, question_records = [], []
corpus_dict = {}
for index, line in enumerate(random_sample):
    new_indices = []
    for corpus_id in line["target_indices"]:
        if corpus_id not in corpus_dict:  # 只保存用到的Image
            corpus_dict[corpus_id] = len(corpus_records)
            corpus_records.append({
                "text": corpus_id,
                "id": len(corpus_records)
            })
        new_indices.append(corpus_dict[corpus_id])
    question_records.append(({
        "id": index,
        "question": line["question"],
        "target_indices": new_indices,
    }))

# === 新增关键部分：补充额外图片 ===
current_count = len(corpus_records)
if current_count < target_corpus_count:
    need_count = target_corpus_count - current_count

    # 获取所有图片ID并排除已选corpus
    all_corpus_ids = corpus['id']
    remaining_ids = [img_id for img_id in all_corpus_ids
                     if img_id not in corpus_dict]  # [1,2](@ref)

    # 随机选择所需数量的额外图片
    additional_ids = random.sample(remaining_ids, min(need_count, len(remaining_ids)))

    # 添加到图片记录
    for img_id in additional_ids:
        new_id = len(corpus_dict)
        corpus_dict[img_id] = new_id
        corpus_records.append({
            "text": img_id,
            "id": new_id
        })

questions_df = pd.DataFrame(question_records)
questions_test = Dataset.from_pandas(questions_df)


# 第二阶段：分块创建数据集d
def image_gen():
    for record in corpus_records:
        yield {
            "id": record["id"],
            "text": corpus[record["text"]]["text"]  # 存储原始二进制数据
        }


# 使用生成器创建图像数据集，这样可以节约内存因为是异步创建，创建好会自动存储在磁盘中
corpus_dataset = Dataset.from_generator(
    image_gen,
    features=Features({
        "id": Value("int64"),
        "text":  Value('string')
    }),
)

# 构建数据集字典
final_dataset = DatasetDict({
    "questions": questions_test,
    "corpus": corpus_dataset
})

# 保存处理后的数据集
final_dataset.save_to_disk("processed_datas/NQ-Resize")
