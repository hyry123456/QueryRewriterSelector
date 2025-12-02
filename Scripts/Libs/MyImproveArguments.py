import configargparse


def load_arguments(fun_list):
    parser = configargparse.ArgumentParser()
    parser.add_argument("-c", "--config", required=True, is_config_file=True, help="config file path")
    for fun in fun_list:
        fun(parser)
    args = parser.parse_args()
    return args


def load_process_arguments(parser):
    parser.add_argument("--test_ratio", type=float, default=0.1, help="测试的数量")
    parser.add_argument("--dataset_path", type=str, default=None, help="处理的数据集")
    parser.add_argument("--compute_fun", type=str, default=None, help="处理的行为")
    parser.add_argument("--out_path", type=str, default=None, help="输出的路径")
    parser.add_argument("--query_count", type=int, default=1000, help="问题的数量")
    parser.add_argument("--image_count", type=int, default=1000, help="图片的数量")


def load_grpo_arguments(parser):
    parser.add_argument("--extractor", type=str, default=None, help="使用的提取器")
    parser.add_argument("--lora_alpha", type=int, default=256, help="使用lora时alpha值，设置r为这个值的一半")
    parser.add_argument("--eval_image_emb_count", type=int, default=8, help="评估时图片的编码数量，2080太弱了，只能区别处理")
    parser.add_argument("--emb_dir", type=str, default=None, help="用来评估Colpail的向量文件夹")
    parser.add_argument("--test_emb_dir", type=str, default=None, help="用来测试的文件夹")
    parser.add_argument("--beta", type=float, default=0.04, help="用来控制优势函数的更新幅度，越大则允许变化越大")
    parser.add_argument("--system_prompt", type=str, default=None, help="设置的提示")
    parser.add_argument("--generate_k", type=int, default=24, help="随机的数量")
    parser.add_argument("--top_k", type=int, default=3000, help="筛选的数量")
    parser.add_argument("--reward_weights", type=lambda s: [float(x) for x in s.split(",")], help="奖励分数的权重，例如：‘1.0,1.0’")
    parser.add_argument("--use_ori_query", type=bool, default=False, help="是否使用对比检索，即以检索本身作为最低分")
    parser.add_argument("--num_generations", type=int, default=4, help="每个设备生成的数量")



def load_eval_arguments(parser):
    parser.add_argument("--test_dataset_path", type=str, help="评估使用的数据集路径")
    parser.add_argument("--out_path", type=str, default=None, help="输出的文件夹位置")
    parser.add_argument("--eval_ds_ratio", type=float, default=0.02, help="评估模型时使用的数据量")
    parser.add_argument("--eval_steps", type=int, default=10, help="多少次进行一轮评估")
    parser.add_argument("--eval_batch_size", type=int, default=32, help="评估模型的批数量")
    parser.add_argument("--use_ratio", type=float, default=1, help="使用的训练样本比例")


def load_train_arguments(parser):
    parser.add_argument("--dataset_name", type=str)
    parser.add_argument("--epochs", type=int, default=2, help="训练的次数")
    parser.add_argument("--learning_rate", type=float, default=5e-5, help="学习率")
    parser.add_argument("--train_model_name", type=str, help="运行的模型")
    parser.add_argument("--early_break_count", type=int, default=3, help="早停数量")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="梯度累积次数")
    parser.add_argument("--train_dataset_path", type=str, help="训练使用的数据集路径")

def load_multi_retrival_arguments(parser):
    parser.add_argument("--doc_count", type=int, default=3, help="使用的文档数量")
    parser.add_argument("--corpus_dataset_path", type=str, help="文档数据集路径")


def load_check_dataset_quality(parser):
    parser.add_argument("--dataset_path", type=str, default=None, help="检查的数据集")
    parser.add_argument("--model_path", type=str, default=None, help="使用的模型")
    parser.add_argument("--out_path", type=str, default=None, help="输出的路径")
    parser.add_argument("--area", type=str, default=None, help="数据集的领域")
    parser.add_argument("--score", type=float, default=0.4, help="选择的分数")


def evaluate_final(parser): #用于最终的模型评估
    parser.add_argument("--dataset_path", type=str, default=None, help="检查的数据集")
    parser.add_argument("--image_emb", type=str, default=None, help="图片向量")
    parser.add_argument("--model_path", type=str, default=None, help="使用的模型")
    parser.add_argument("--reward_path", type=str, default=None, help="奖励模型的路径")
    parser.add_argument("--lora_path", type=str, default=None, help="lora模型")
    parser.add_argument("--out_path", type=str, default=None, help="输出路径")
    parser.add_argument("--use_grpo", type=bool, default=False, help="是否使用改写")
    parser.add_argument("--system_prompt", type=str, default=None, help="设置的提示")
    parser.add_argument("--num_generations", type=int, default=4, help="每个设备生成的数量")
    parser.add_argument("--eval_batch", type=int, default=32, help="评估大小")


def reward_argument(parser):
    parser.add_argument("--early_break_count", type=int, default=3, help="早停数量")
    parser.add_argument("--out_path", type=str, default=None, help="输出的路径")
    parser.add_argument("--eval_steps", type=int, default=256, help="多少次进行一轮评估")
    parser.add_argument("--epochs", type=int, default=2, help="训练的次数")
    parser.add_argument("--learning_rate", type=float, default=5e-5, help="学习率")
    parser.add_argument("--batch_size", type=int, default=32, help="评估模型的批数量")
    parser.add_argument("--dataset_path", type=str, help="训练使用的数据集路径")


"""-------------------------------------------NewVLM--------------------------------------------------------------"""
