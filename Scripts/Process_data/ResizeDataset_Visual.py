#重新设置数据集大小，标准化质量
from datasets import load_from_disk, DatasetDict, Dataset
import random
from datasets import Features, Value
import pandas as pd
from datasets import Image as ImageFeature

data_dict = load_from_disk("processed_datas/SlideVQA-processed-2")
questions = data_dict["questions"]
images = data_dict["images"]

target_image_count, target_query_count = 8000, 2500

shuffled_dataset = questions.shuffle(seed=42)  # 先打乱顺序
random_sample = shuffled_dataset.select(range(target_query_count))  # 再选择前1000个

# test需要构建一个小型的图片数据集
small_image_target_id, image_records, question_records = [], [], []
image_dict = {}
for index, line in enumerate(random_sample):
    if line["image_id"] not in image_dict:  # 只保存用到的Image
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
final_dataset.save_to_disk("processed_datas/SlideVQA-Resize")
