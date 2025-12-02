#处理组奖励的代码
from datasets import load_from_disk

def group2triplet():
    group_dl = load_from_disk("processed_datas/Rewrite_reward-no_log-Temp")
    group_len = len(group_dl)
    for i in range(group_len):
        #首先筛选出分数关系
        all_query, scores = group_dl[i]["all_query"], group_dl[i]["all_query"]
