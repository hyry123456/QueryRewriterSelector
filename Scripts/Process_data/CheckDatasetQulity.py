#检查数据集质量，通过赛选数据质量判断效果

from Scripts.Libs.MyImproveArguments import load_arguments, load_check_dataset_quality
from datasets import load_from_disk
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, BitsAndBytesConfig
from torch.utils.data import DataLoader, DistributedSampler
import torch.nn.functional as F
import torch.distributed as dist
from tqdm import tqdm
import torch.multiprocessing as mp
from datasets import Dataset, DatasetDict
from transformers.utils.import_utils import is_flash_attn_2_available
from Scripts.Libs.Tools import check_gpu_architecture


def get_prompt_query(query):
    prompt = f"I have some QA data here, and you can observe that the questions can be divided into two categories: " \
            f"\nThe category #A: When you see this question alone without a given document, you are sure to find a unique document in a corpus to provide a unique answer." \
            f"\nThe category #B: When you see this question alone without a given document, you will find hard to locate a document to give a deterministic answer for this question, because you will find multiple candidate documents in a corpus, which may lead to different answers for this question. " \
            f"\nThe number mentioned on the right of the leftside margin? #B " \
            f"\nWhat is the date mentioned in the second table? #B " \
            f"\nWhat is the full form of PUF? #A What is the number at the bottom of the page, in bold? #B " \
            f"\nWho presented the results on cabin air quality study in commercial aircraft? #A " \
            f"\nWhat is the name of the corporation? #B To whom this is addressed? #B " \
            f"\nHow many one-on-one interviews were completed during April 10th through the April 12th? #A " \
            f"\nWhat is the subject of the document/letter? #B " \
            f"\nWho sent the letter? #B Heading of the document? #B " \
            f"\nWhat is the slope mentioned in the first table? #B " \
            f"\nWhere were the two magnesium containing papers made at? #A " \
            f"\nwhat is the date in the letter? #B " \
            f"\nWhat is the date mentioned in the letter? #B " \
            f"\nWhich part of Virginia is this letter sent from? #B " \
            f"\nwho were bothered by cigarette odors? #A which cigarette would be better if offered on a thicker cigarette? #A " \
            f"\nCigarettes will be produced and submitted to O/C Panel for what purpose? #A " \
            f"\nWhat is the heading of first table? #B " \
            f"\nWhat is RIP-6 value for KOOL KS? #A " \
            f"\nWhich hetero-atoms does polar compounds contain? #A " \
            f"\nOne variable that has implicitly not been controlled? #B " \
            f"\nWhich corporation’s letterhead is this? #B what is the contact person name mentioned in letter? #B " \
            f"\nwhat is the date mentioned in this letter? #B " \
            f"\nAnother model of the 83mm with zero ventilation will be made at Semiworks within how many weeks? #A " \
            f"\nHand sheets were made utilizing a 30% level of which component? #A " \
            f"\nWhat is the source? #B " \
            f"\nWhat is the heading of the document? #B " \
            f"\nWhat is the subject? #B " \
            f"\nWhich test is used to evaluate ART menthol levels that has been shipped? #A " \
            f"\nHow much percent had not noticed any difference in the odor of VSSS? #A " \
            f"\nWhat is the cigarette code of RIP-6(W/O Filter) 21/4SE? #A " \
            f"\nWhat is the meeting date? #B " \
            f"\nwhat is the subject of this letter? #B " \
            f"\nwhat is the index for Retention of Franchise? #B " \
            f"\nWhat is the heading of second table? #B What is the full form of POVC? #A " \
            f"\nwhat mm Marlboro Menthol were subjectively smoked by the Richmond Panel? #A " \
            f"\nWhat sort of communication/letter is this? #B " \
            f"\nAccording to the listed requirements, what must be the age group of female smokers? #A " \
            f"\nHow many one-on-one interviews were completed during April 10th through the April 12th? #A " \
            f"\nDuring the process of prototype production and ringtipping, some cigarettes were observed to have burn holed in which paper? #A " \
            f"\nHow many distinct mechanisms appear to play a role in the breakup of a smoke column into a multi-dimensional flowfield? #A " \
            f"\nWhere was the conference held? #B Who is in cc in this letter? #B " \
            f"\nUnder BOLD, primary production of Blend #24- will be completed by which date? #A " \
            f"\n{ query } #"
    # result = prompt.replace("{{query}}", query)
    return prompt


class Dataset_collate:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def simple_collate(self, features):
        """案例输入，处理一般的数据"""
        queries, indexs, tems = [], [], []
        for feature in features:
            queries.append(get_prompt_query(feature["question"]))
            indexs.append(feature["id"])
            tems.append(feature["question"])

        inputs = self.tokenizer(queries, padding=True, return_tensors="pt",
                               add_special_tokens=False)
        return inputs, indexs, tems


def check_quality(rank, world_size, args, queue):
    print(rank)
    dist.init_process_group(
        backend='gloo',
        init_method='tcp://127.0.0.1:23456',
        rank=rank,
        world_size=world_size
    )


    """只进行数据集检查，不进行筛选"""
    data_dict = load_from_disk(args.dataset_path)
    question_set = data_dict["questions"]
    # split_dataset = question_set.train_test_split(
    #     test_size=0.08,
    #     seed=42  # 固定随机种子
    # )
    # question_set = split_dataset["test"]
    question_count = len(question_set)
    # dataset = dataset.add_column("ID", list(range(0, len(dataset))))
    model = AutoModelForCausalLM.from_pretrained(args.model_path,
                                                 torch_dtype=torch.float16,
                                                 attn_implementation="flash_attention_2" if is_flash_attn_2_available()
                                                                                            and check_gpu_architecture()
                                                 else None,
                                                 device_map=f"cuda:{rank}"
                                                 )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, padding_side='left')
    tokenizer.pad_token = tokenizer.eos_token
    sampler = DistributedSampler(
            question_set,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,  # 验证集不需要shuffle
            seed=42
        )

    collate = Dataset_collate(tokenizer)

    dataloader = DataLoader(
        question_set,
        batch_size=3,  # 为了加快速度，将梯度累积的所有批在同一时刻生成
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate.simple_collate
    )
    # list = tokenizer(["A", "B"])
    ids = [tokenizer.vocab["A"], tokenizer.vocab["B"]]

    if rank == 0:
        progress_bar = tqdm(total=len(dataloader), desc='Main Progress',
                          postfix={'Global Errors': 0})

    error = torch.zeros(1, dtype=torch.int32).cuda()  # 使用GPU tensor加速通信
    yes = torch.zeros(1, dtype=torch.int32).cuda()  # 使用GPU tensor加速通信
    result = []
    for inputs, indexs, tems in dataloader:
        with torch.no_grad():
            inputs = {k: v.to(rank) for k, v in inputs.items()}

            out = model(**inputs)
            last = F.softmax(out.logits[:, -1, ids], dim=1)

        for i in range(last.shape[0]):
            if last[i][0] - last[i][1] > args.score:
                # print("正确")
                # print(tems[i])
                result.append(indexs[i])
                yes += 1
            else:
                error += 1
        global_error = error.clone()
        global_yes = yes.clone()
        dist.all_reduce(global_error, op=dist.ReduceOp.SUM, async_op=False)
        dist.all_reduce(global_yes, op=dist.ReduceOp.SUM, async_op=False)
        # print(last[i][0] - last[i][1])
        if rank == 0 and progress_bar is not None:
            progress_bar.update(1)
            progress_bar.set_postfix({'Global Errors': global_error.item(), "global_yes": global_yes.item(),
                                      'predict final size': int(question_count * global_yes.item() / (global_error.item() +
                                                                                                  global_yes.item()))})

        # if len(result) >= 3:
        #     break


    queue.put((rank, result))




if __name__ == '__main__':
    args = load_arguments([load_check_dataset_quality])
    manager = mp.Manager()
    queue = manager.Queue()
    print(f"输出路径:{args.out_path}")

    world_size = 3
    mp.spawn(check_quality, args=(world_size, args, queue), nprocs=world_size)
    # check_quality(0, 1, args, queue)

    all_results = [queue.get() for _ in range(world_size)]

    # 根据rank进行排序,得到一个(rank, result)数组
    all_results.sort(key=lambda x: x[0])

    #把所有数据提取出来，合并为一个数组
    all_results = [data for rank in all_results for data in rank[1]]
    print(all_results)
    sorted_data = sorted(all_results)   #将ID排序

    data_dict = load_from_disk(args.dataset_path)
    images = data_dict["images"]
    questions = data_dict["questions"]

    print(f"sorted_data len {len(sorted_data)}")

    question_dataset = []
    for index in tqdm(sorted_data, desc="sort"):
        # print(index)
        value = {}
        line = questions[index]
        value["question"] = line["question"]
        value["id"] = len(question_dataset)    #设置一个新的id
        # value["options"] = line["options"]
        value["area"] = args.area
        value["image_id"] = line["image_id"]

        question_dataset.append(value)

    print(f"data count {len(question_dataset)}")
    question_dataset = Dataset.from_list(question_dataset)

    dataset_dict = DatasetDict({"images": images, "questions": question_dataset})
    dataset_dict.save_to_disk(args.out_path)

    # 确保 `mp.spawn` 在 `__main__` 保护下运行
    # world_size = 4
    # try:
    # mp.spawn(main, args=(world_size, args), nprocs=world_size, join=True)