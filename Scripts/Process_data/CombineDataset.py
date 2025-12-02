#合并数据集的代码，用于合并评估、测试数据集
from datasets import Dataset, DatasetDict, load_from_disk
from tqdm import tqdm
from datasets import Image as ImageFeature
from datasets import Features, Value
import pandas as pd

def save_data(all_ds, out_path):
    data, questions, image_records = [], [], []

    def get_data(ds_dict, index):
        questions_ds, images_ds, name = ds_dict["questions"], ds_dict["images"], ds_dict["name"]
        print(name)
        image_id_dict = {}  #编号映射表
        #先存储所有图片，并映射为实际id
        for image_index, line in enumerate(images_ds):
            image_id_dict[line["image_id"]] = len(image_records)
            image_records.append({
                "id": len(image_records),
                "ds_index": index,  #第几个数组的数据
                "ds_image": image_index #图片的编号
            })

        #构建问题映射
        for question_index, line in enumerate(questions_ds):
            questions.append({
                "id": len(questions),           #实际编号
                "question": line["question"],   #问题内容
                "image_id": image_id_dict[line["image_id"]], #目标图片的最终编号
                "name": name        #名称，评估的时候有用
            })

    for index, ds_dict in enumerate(all_ds):
        get_data(ds_dict, index)

    # 第二阶段：分块创建数据集d
    def image_gen():
        for index, line in enumerate(image_records):
            image_ds = all_ds[line["ds_index"]]["images"]
            yield {
                "image_id": index,
                "image": image_ds[line["ds_image"]]["image"]  # 存储原始二进制数据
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
    final_dataset.save_to_disk(out_path)



def load_ds(dataset_paths, dataset_name):
    all_ds = []
    for index, path in enumerate(dataset_paths):
        dict = load_from_disk(path)
        all_ds.append({"images": dict["images"], "questions": dict["questions"], "name": dataset_name[index]})
        print(f"Images Size {dict['images']} questions {dict['questions']} name {dataset_name[index]}")
    return all_ds

def combine_image_ds():
    # dataset_paths = ["processed_datas/Colpail_Test/arxivqa_test_subsampled",
    #                  "processed_datas/Colpail_Test/docvqa_test_subsampled",
    #                  "processed_datas/Colpail_Test/infovqa_test_subsampled",
    #                  "processed_datas/Colpail_Test/tabfquad_test_subsampled",
    #                  "processed_datas/Colpail_Test/tatdqa_test",
    #                  "processed_datas/VisRAG_Test/VisRAG_ChartTest",
    #                  "processed_datas/VisRAG_Test/VisRAG_PlotQA_Test",
    #                  "processed_datas/VisRAG_Test/VisRAG_SlideVQA_Test"
    #                  ]
    # dataset_name = ["Arxiv", "DocVQA", "Info", "Tabfquad", "Tatd", "Chart", "PlotQA", "SlideVQA"]
    # all_ds = load_ds(dataset_paths, dataset_name)
    # save_data(all_ds, "processed_datas/Colpail_Test/Combine-Test")
    dataset_paths = ["processed_datas/ArxivQA-Resize",
                     "processed_datas/ChartQA-Resize",
                     "processed_datas/InfoVQA-Resize",
                     "processed_datas/MP_DocQA-Resize",
                     "processed_datas/PlotVQA-Resize",
                     "processed_datas/SlideVQA-Resize",
                     ]
    dataset_name = ["Arxiv", "Chart", "Info", "Doc", "PlotQA", "SlideVQA"]
    all_ds = load_ds(dataset_paths, dataset_name)
    save_data(all_ds, "processed_datas/Combine-Train")
    print(all_ds)


def combine_rewriter_ds():
    all_ds = []
    dataset_paths = ["processed_datas/EvaluateDatasetColpail/global_step_64",
                     "processed_datas/EvaluateDatasetColpail/global_step_112",
                     "processed_datas/EvaluateDatasetColpail/global_step_160",
                     "processed_datas/EvaluateDatasetColpail/global_step_256",
                     "processed_datas/EvaluateDatasetColpail/global_step_304",
                     "processed_datas/EvaluateDatasetColpail/global_step_384",
                     "processed_datas/EvaluateDatasetColpail/global_step_448",
                     "processed_datas/EvaluateDatasetColpail/global_step_512"]
    for path in dataset_paths:
        ds = load_from_disk(path)
        for line in ds:
            all_ds.append({
                "ori_q": line["ori_q"],
                "re_q": line["re_q"],
                "name": line["name"],
                "target_id": line["target_id"],
            })
    rewriter_df = pd.DataFrame(all_ds)
    rewriter_ds = Dataset.from_pandas(rewriter_df)

    rewriter_ds.save_to_disk("processed_datas/Reward/Rewriter_combine")

if __name__ == '__main__':
    combine_image_ds()