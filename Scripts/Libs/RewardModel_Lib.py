from transformers import ModernBertForSequenceClassification, BertPreTrainedModel, AutoModel, ModernBertModel
import torch.nn as nn
import os
import torch
from transformers.utils.import_utils import is_flash_attn_2_available
from Scripts.Libs.Tools import check_gpu_architecture
from transformers.modeling_outputs import BaseModelOutputWithPoolingAndCrossAttentions
class loss_fuc:
    def __init__(self, device):
        self.logits_fuc = nn.CrossEntropyLoss(reduction='mean').to(device=device)
        self.scores_fuc = nn.MSELoss(reduction='mean').to(device=device)

    def __call__(self, logits, labels):
        # return
        logits_loss = self.logits_fuc(logits, labels)
        return logits_loss



class ModernBertPredictionHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.dense = nn.Linear(config.hidden_size, config.hidden_size, False)

        self.act = nn.GELU()
        self.norm = nn.LayerNorm(config.hidden_size, eps=1e-05, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.norm(self.act(self.dense(hidden_states)))







def batch_row_cosine_sim(matrix1, matrix2):
    """
    计算两个矩阵每一行的余弦相似度
    返回:
        形状为 (32,) 的 Tensor
    """
    # 归一化行向量（添加 eps 防除零）
    norm1 = torch.norm(matrix1, dim=1, keepdim=True)
    norm2 = torch.norm(matrix2, dim=1, keepdim=True)
    matrix1_norm = matrix1 / (norm1 + 1e-10)
    matrix2_norm = matrix2 / (norm2 + 1e-10)

    # 点积 = 相似度（因已归一化）
    return torch.sum(matrix1_norm * matrix2_norm, dim=1)

# class RewardBert(nn.Module):
#     def __init__(self, path, dropout_prob=0.1, num_layers=1, device="cpu"):
#         super().__init__()
#
#         self.bert_module = AutoModel.from_pretrained(path, output_hidden_states=True,
#                                                      # attn_implementation="flash_attention_2" if is_flash_attn_2_available()
#                                                      #                                            and check_gpu_architecture() else None,
#                                                      torch_dtype=torch.bfloat16
#                                                      ).to(device)
#         self.bert_config = self.bert_module.config
#         out_dims = self.bert_config.hidden_size
#         self.attention_layers = nn.ModuleList([
#             nn.TransformerEncoderLayer(
#                 d_model=self.bert_config.hidden_size,
#                 nhead=32,  # 与原始头数一致
#                 dim_feedforward=4 * self.bert_config.hidden_size,  # FFN扩展维度
#                 dropout=dropout_prob,
#                 activation='gelu',
#                 batch_first=True,
#                 norm_first=True  # 先归一化提升稳定性[6](@ref)
#             ).to(torch.bfloat16).to(device)
#             for _ in range(num_layers)])
#         self.classifier = nn.Sequential(
#             nn.Linear(out_dims, out_dims, True),
#             nn.GELU(),
#             nn.LayerNorm(out_dims, eps=1e-05, bias=True),
#             nn.Dropout(dropout_prob),
#             nn.Linear(out_dims, 2),
#         ).to(torch.bfloat16).to(device)
#         self.pre_attn_norm = nn.LayerNorm(
#             self.bert_config.hidden_size,
#             eps=1e-05,
#             bias=False
#         ).to(torch.bfloat16).to(device)
#
#     def forward(self, ori_inputs, re_inputs, **kwargs):
#         ori_outputs = self.bert_module(**ori_inputs)
#         re_outputs = self.bert_module(**re_inputs)
#         # pooled_ori = ori_outputs.last_hidden_state.detach()
#         # pooled_re = re_outputs.last_hidden_state.detach()
#         pooled_ori = ori_outputs.last_hidden_state
#         pooled_re = re_outputs.last_hidden_state
#
#         # 合并输出与Mask（假设序列等长）
#         ori_mask, re_mask = ori_inputs["attention_mask"], re_inputs["attention_mask"]
#
#         combined = torch.cat([pooled_ori, pooled_re], dim=1)  # [batch, 2*seq_len, 768]
#         combined_mask = torch.cat([ori_mask, re_mask], dim=1)  # [batch, 2*seq_len]
#         # combined = pooled_ori # [batch, 2*seq_len, 768]
#         # combined_mask = ori_mask  # [batch, 2*seq_len]
#         combined = self.pre_attn_norm(combined)  # 归一化提升稳定性
#         # re_last_hidden_state = (pooled_re * re_mask.unsqueeze(-1)).sum(dim=1) / re_mask.sum(
#         #     dim=1, keepdim=True
#         # )
#         # 自注意力层（Key=Value=Query）
#         # attn_output, _ = self.attn(
#         #     query=combined,
#         #     key=combined,
#         #     value=combined,
#         #     key_padding_mask=(combined_mask == 0)  # 0表示padding
#         # )
#         for layer in self.attention_layers:
#             # 带掩码的多头注意力计算[3](@ref)
#             combined = layer(
#                 src=combined,
#                 src_key_padding_mask=(combined_mask == 0)
#             )
#
#         combine_last_hidden_state = (combined * combined_mask.unsqueeze(-1)).sum(dim=1) / combined_mask.sum(
#             dim=1, keepdim=True
#         )
#         # ori_last_hidden_state = (pooled_ori * ori_mask.unsqueeze(-1)).sum(dim=1) / ori_mask.sum(
#         #     dim=1, keepdim=True
#         # )
#
#         #对反向传播及逆行截断
#         # if self.train_bert:
#         #     x = torch.cat([pooled_ori, pooled_re], dim=-1)
#         # else:
#         #     x = torch.cat([pooled_ori.detach(), pooled_re.detach()], dim=-1)
#         # ori_last_hidden_state = pooled_ori * ori_mask.unsqueeze(-1)
#         # re_last_hidden_state = pooled_re * re_mask.unsqueeze(-1)
#         # print(x.shape)
#         logits = self.classifier(combine_last_hidden_state)   # 转置对应输入
#         # logits = self.classifier(ori_last_hidden_state)   # 转置对应输入
#         return logits
#
#
#     # def forward(self, inputs, **kwargs):
#     #     outputs = self.bert_module(**inputs)
#     #     pooled_ori = outputs.last_hidden_state
#     #     # 对反向传播及逆行截断
#     #     if self.train_bert:
#     #         x = pooled_ori
#     #     else:
#     #         x = pooled_ori.detach()
#     #     # out = self.classifier(x.permute(0, 2, 1))   # 转置对应输入
#     #     out = self.classifier(x[:, 0, :])   # 转置对应输入
#     #     return out
#
#     def save(self, path):
#         # 创建保存目录
#         os.makedirs(path, exist_ok=True)
#
#         # 保存 BERT 模型（含配置文件）
#         self.bert_module.save_pretrained(path)  # 自动生成 config.json 和 pytorch_model.bin[2,3](@ref)
#
#         def save_model(model, name):
#             torch.save(
#                 {f"{name}_state_dict": model.state_dict()},
#                 os.path.join(path, f"{name}_weights.pth")
#             )
#
#         save_model(self.classifier, "classifier")
#         save_model(self.pre_attn_norm, "pre_attn_norm")
#         save_model(self.attention_layers, "attention_layers")
#         # save_model(self.classifier, "classifier")
#
#
#     @staticmethod
#     def load(path, dropout_prob=0.1):
#         # 加载 BERT 基础模型
#         bert_model = AutoModel.from_pretrained(path, output_hidden_states=True,
#                                                      attn_implementation="flash_attention_2" if is_flash_attn_2_available()
#                                                                                                 and check_gpu_architecture() else None,
#                                                      torch_dtype=torch.bfloat16)
#
#         # 初始化自定义模型
#         model = RewardBert(path, dropout_prob=dropout_prob)  # 第二次加载就不需要担心反向传播有问题了
#         model.bert_module = bert_model
#
#         # 加载投影层参数
#         def load_model(model, name):
#             projector_weights = torch.load(os.path.join(path, f"{name}_weights.pth"))
#             model.load_state_dict(projector_weights[f"{name}_state_dict"])
#         load_model(model.classifier, "classifier")
#         load_model(model.pre_attn_norm, "pre_attn_norm")
#         load_model(model.attention_layers, "attention_layers")
#
#         return model


from transformers import T5Model


class RewardBert(nn.Module):
    def __init__(self, path, dropout_prob=0.1, num_layers=1, device="cpu"):
        super().__init__()

        # self.bert_module = AutoModel.from_pretrained(path, output_hidden_states=True,
        #                                              # attn_implementation="flash_attention_2" if is_flash_attn_2_available()
        #                                              #                                            and check_gpu_architecture() else None,
        #                                              torch_dtype=torch.bfloat16
        #                                              ).to(device)
        self.bert_module = T5Model.from_pretrained("out_models/t5_rewrite_model/checkpoint-500").to(device)
        self.bert_config = self.bert_module.config
        out_dims = self.bert_config.hidden_size
        self.attention_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=self.bert_config.hidden_size,
                nhead=32,  # 与原始头数一致
                dim_feedforward=4 * self.bert_config.hidden_size,  # FFN扩展维度
                dropout=dropout_prob,
                activation='gelu',
                batch_first=True,
                norm_first=True  # 先归一化提升稳定性[6](@ref)
            ).to(torch.bfloat16).to(device)
            for _ in range(num_layers)])
        self.classifier = nn.Sequential(
            nn.Linear(out_dims, out_dims, True),
            nn.GELU(),
            nn.LayerNorm(out_dims, eps=1e-05, bias=True),
            nn.Dropout(dropout_prob),
            nn.Linear(out_dims, 2),
        ).to(torch.bfloat16).to(device)
        self.pre_attn_norm = nn.LayerNorm(
            self.bert_config.hidden_size,
            eps=1e-05,
            bias=False
        ).to(torch.bfloat16).to(device)

    def forward(self, ori_inputs, re_inputs, **kwargs):
        ori_outputs = self.bert_module(**ori_inputs).encoder_last_hidden_state
        print(ori_outputs)
        re_outputs = self.bert_module(**re_inputs)
        # pooled_ori = ori_outputs.last_hidden_state.detach()
        # pooled_re = re_outputs.last_hidden_state.detach()
        pooled_ori = ori_outputs.last_hidden_state
        pooled_re = re_outputs.last_hidden_state

        # 合并输出与Mask（假设序列等长）
        ori_mask, re_mask = ori_inputs["attention_mask"], re_inputs["attention_mask"]

        combined = torch.cat([pooled_ori, pooled_re], dim=1)  # [batch, 2*seq_len, 768]
        combined_mask = torch.cat([ori_mask, re_mask], dim=1)  # [batch, 2*seq_len]
        # combined = pooled_ori # [batch, 2*seq_len, 768]
        # combined_mask = ori_mask  # [batch, 2*seq_len]
        combined = self.pre_attn_norm(combined)  # 归一化提升稳定性
        # re_last_hidden_state = (pooled_re * re_mask.unsqueeze(-1)).sum(dim=1) / re_mask.sum(
        #     dim=1, keepdim=True
        # )
        # 自注意力层（Key=Value=Query）
        # attn_output, _ = self.attn(
        #     query=combined,
        #     key=combined,
        #     value=combined,
        #     key_padding_mask=(combined_mask == 0)  # 0表示padding
        # )
        for layer in self.attention_layers:
            # 带掩码的多头注意力计算[3](@ref)
            combined = layer(
                src=combined,
                src_key_padding_mask=(combined_mask == 0)
            )

        combine_last_hidden_state = (combined * combined_mask.unsqueeze(-1)).sum(dim=1) / combined_mask.sum(
            dim=1, keepdim=True
        )
        # ori_last_hidden_state = (pooled_ori * ori_mask.unsqueeze(-1)).sum(dim=1) / ori_mask.sum(
        #     dim=1, keepdim=True
        # )

        #对反向传播及逆行截断
        # if self.train_bert:
        #     x = torch.cat([pooled_ori, pooled_re], dim=-1)
        # else:
        #     x = torch.cat([pooled_ori.detach(), pooled_re.detach()], dim=-1)
        # ori_last_hidden_state = pooled_ori * ori_mask.unsqueeze(-1)
        # re_last_hidden_state = pooled_re * re_mask.unsqueeze(-1)
        # print(x.shape)
        logits = self.classifier(combine_last_hidden_state)   # 转置对应输入
        # logits = self.classifier(ori_last_hidden_state)   # 转置对应输入
        return logits

    def save(self, path):
        # 创建保存目录
        os.makedirs(path, exist_ok=True)

        # 保存完整模型状态
        torch.save({
            'bert_state': self.bert.state_dict(),
            'mlm_state': self.mlm.state_dict() if self.mlm else None,
            'cls_head_state': self.cls_head.state_dict(),
            'model_config': self.config
        }, os.path.join(path, "model_weights.pth"))

    def load(self, path):
        # 加载模型权重
        checkpoint = torch.load(os.path.join(path, "model_weights.pth"))

        # 加载各部分权重
        self.bert.load_state_dict(checkpoint['bert_state'])
        if self.mlm and checkpoint['mlm_state']:
            self.mlm.load_state_dict(checkpoint['mlm_state'])
        self.cls_head.load_state_dict(checkpoint['cls_head_state'])



from transformers import BertPreTrainedModel, AutoModel, BertForMaskedLM


class DualTaskBERT(BertPreTrainedModel):
    def __init__(self, config, path):
        super().__init__(config)
        # self.bert = BertModel(config)
        self.bert = AutoModel.from_pretrained(path)
        out_dims = config.hidden_size
        # 二分类头（替代原始NSP）
        self.cls_head = nn.Sequential(
            nn.Linear(out_dims, out_dims, True),
            nn.GELU(),
            nn.LayerNorm(out_dims, eps=1e-05, bias=True),
            nn.Dropout(config.hidden_dropout_prob),
            nn.Linear(out_dims, 2),
        )
        # MLM头（复用原始实现）
        self.mlm = BertForMaskedLM(config) if hasattr(config, 'vocab_size') else None

    def forward(self, inputs, cls_labels=None, mlm_labels=None):
        outputs = self.bert(**inputs)
        sequence_output = outputs.last_hidden_state
        if isinstance(outputs, BaseModelOutputWithPoolingAndCrossAttentions):
            pooled_output = outputs.pooler_output
        else:
            pooled_output = outputs.last_hidden_state[:, 0, :]

        # 任务1：句子质量二分类（[CLS]输出）
        cls_logits = self.cls_head(pooled_output)
        cls_loss = torch.nn.CrossEntropyLoss(reduction='mean')(cls_logits, cls_labels) if cls_labels is not None else 0

        # 任务2：合并序列MLM
        # print(sequence_output)
        mlm_outputs = self.mlm(
            inputs_embeds=sequence_output,  # 关键：传入隐藏状态而非原始输入
            attention_mask=inputs["attention_mask"])  # [batch, seq_len, vocab_size]
        mlm_logits = mlm_outputs.logits
        mlm_loss = torch.nn.CrossEntropyLoss(reduction='mean')(
            mlm_logits.view(-1, self.config.vocab_size),
            mlm_labels.view(-1)
        ) if mlm_labels is not None else 0

        return {"loss": cls_loss * 0.6 + mlm_loss * 0.4, "cls_logits": cls_logits}

    @staticmethod
    def cls_acc(cls_logits, cls_labels):
        prods = torch.argmax(cls_logits, dim=1)
        acc = (prods == cls_labels).sum().cpu()
        return acc

    def save(self, path):
        # 创建保存目录
        os.makedirs(path, exist_ok=True)

        # 保存完整模型状态
        torch.save({
            'bert_state': self.bert.state_dict(),
            'mlm_state': self.mlm.state_dict() if self.mlm else None,
            'cls_head_state': self.cls_head.state_dict(),
            'model_config': self.config
        }, os.path.join(path, "model_weights.pth"))

    def load(self, path):
        # 加载模型权重
        checkpoint = torch.load(os.path.join(path, "model_weights.pth"), weights_only=False)

        # 加载各部分权重
        self.bert.load_state_dict(checkpoint['bert_state'])
        if self.mlm and checkpoint['mlm_state']:
            self.mlm.load_state_dict(checkpoint['mlm_state'])
        self.cls_head.load_state_dict(checkpoint['cls_head_state'])


class reward_tools:
    def __init__(self, tokenizer, bert):
        self.tokenizer = tokenizer
        self.bert = bert

    def get_better(self, ori_q, re_q):
        ori_q = ori_q * len(re_q)
        paired_inputs = self.tokenizer(
            ori_q, re_q,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(self.bert.device)
        # input_ids = paired_inputs["input_ids"]
        outputs = self.bert.bert(**paired_inputs)
        sequence_output = outputs.last_hidden_state
        if isinstance(outputs, BaseModelOutputWithPoolingAndCrossAttentions):
            pooled_output = outputs.pooler_output
        else:
            pooled_output = outputs.last_hidden_state[:, 0, :]
        #     # input_ids,
        #     # attention_mask=paired_inputs["attention_mask"],
        #     # token_type_ids=paired_inputs["token_type_ids"],
        #     # return_dict=True
        # pooled_output = outputs.pooler_output
        cls_logits = torch.softmax(self.bert.cls_head(pooled_output), dim=-1)
        col = cls_logits[:, 1]    #为改进的概率
        max_index = torch.argmax(col)
        if cls_logits[max_index, 1] > 0.8:
            return max_index
        else:
            return -1


