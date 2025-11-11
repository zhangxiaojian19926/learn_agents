import torch
import torch.nn as nn
import math

# --- 位置编码
# 解决问题：对于自注意力来说，“agent
# learns” 和 “learns agent” 这两个序列是完全等价的，因为它只关心词元之间的关系，而忽略了它们的排列。为了解决
# 这个问题，Transformer 引入了位置编码 (Positional Encoding)
class PositionalEncoding(nn.Module):
    """
    位置编码模块，为输入序列添加位置信息
    """
    def __init__(self, d_model:int, dropout:float = 0.1, max_len:int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # 创建一个足够常的位置编码矩阵
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        
        # pe （positional encoding)的大小（max_len, d_model)
        pe = torch.zeros(1, max_len, d_model)
        
        # 偶数维度使用sin，奇数上使用cos
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        
        # 将pe注册为buffer，这样它们就可以被保存在模型中
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x.size(0)为batch_size
        # 将位置编码加到输入序列上
        x = x + self.pe[:x.size(0)] # type: ignore
        return self.dropout(x)

class MultiHeadAttention(nn.Module):
    """
    多头注意力模块
    """
    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model 必须是 num_heads 的整数倍"
        self.num_heads = num_heads # 头数
        self.d_model = d_model # 嵌入维度
        self.d_k = d_model // num_heads # 每个头的维度
        
        # 定义QKV映射
        self.W_q = nn.Linear(d_model, d_model) ## 查询映射
        self.W_k = nn.Linear(d_model, d_model) # 键映射
        self.W_v = nn.Linear(d_model, d_model) # 值映射
        self.W_o = nn.Linear(d_model, d_model) # 输出映射
    
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        """计算注意力权重"""
        # 1. 计算注意力得分(QK^T),K.transpose(-2, -1)是矩阵转置
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # 2. 应用掩码
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
        
        # 3. 计算注意力权重
        attn_probs = torch.softmax(attn_scores, dim=-1)
        
        # 4. 计算加权值
        attn_output = torch.matmul(attn_probs, V)
        
        return attn_output
    
    def split_heads(self, x):
        """将输入张量拆分为多个头"""
        # 输入形状: (batch_size, seq_len, d_model)
        batch_size, seq_len, d_model = x.size()
        # 拆分并转置为: (batch_size, num_heads, seq_len, d_k)
        x = x.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        return x
    
    def combine_heads(self, x):
        """将多头结果组合为单个输出"""
        # 输入形状: (batch_size, num_heads, seq_len, d_k)
        batch_size, num_heads, seq_len, d_k = x.size()
        # 转置并合并为: (batch_size, seq_len, d_model)
        x = x.transpose(1, 2).contiguous().view(batch_size, seq_len, self.num_heads * self.d_k)
        return x

    def forward(self, query, key, value, mask=None):
        #1. 对Q K V进行线性变换 + 拆分多头
        Q = self.split_heads(self.W_q(query))
        K = self.split_heads(self.W_k(key))
        V = self.split_heads(self.W_v(value))
        
        # 2. 计算缩放点积注意力
        attn_output = self.scaled_dot_product_attention(Q, K, V, mask)
        
        # 3. 合并多头结果
        attn_output = self.combine_heads(attn_output)
        
        # 4. 线性变化输出
        output = self.W_o(attn_output)
        
        return output

# 逐位置的前馈神经网络
class PositionWiseFeedForward(nn.Module):
    """
    位置感知前馈模块
    """
    def __init__(self, d_model, d_ff, dropout):
        super(PositionWiseFeedForward, self).__init__()  # 注意：原代码少了逗号，这里修正
        self.liner1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # x形状：(batch_size, seq_len, d_model)
        x = self.liner1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        # 输出形状：(batch_size, seq_len, d_model)
        return x
    
# ---编码核心层---
class EncoderLayer(nn.Module):
    """
    编码核心层
    """
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super(EncoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)  # 补全实例化
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff, dropout)  # 补全实例化
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)  # 原代码变量名打错，修正为dropout
    
    def forward(self, x, mask):
        # 残差链接与层归一化
        # 1. 多头注意力
        attn_output = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))  # 修正dropout变量
        
        # 2. 前馈网络
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))  # 修正dropout变量
        
        return x
    
# --- 解码核心层 ---

class DecoderLayer(nn.Module):
    """
    解码核心层
    """
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super(DecoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)  # 补全实例化
        self.cross_attn = MultiHeadAttention(d_model, num_heads)  # 补全实例化
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff, dropout)  # 补全实例化
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)  # 原代码变量名打错，修正为dropout
    
    def forward(self, x, encoder_output, src_mask, tgt_mask):
        # 残差链接与层归一化
        # 1. 自注意力
        attn_output = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))  # 修正dropout变量
        
        # 2. 外部注意力
        cross_attn_output = self.cross_attn(x, encoder_output, encoder_output, src_mask)
        x = self.norm2(x + self.dropout(cross_attn_output))  # 修正dropout变量
        
        # 3. 前馈网络
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))  # 修正dropout变量
        
        return x
    
