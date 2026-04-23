import torch
import torch.nn as nn

class SimpleLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=1, dropout=0.1, bidirectional=False):
        super(SimpleLSTM, self).__init__()

        # 定义 LSTM 层，可以选择是否使用双向 LSTM
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout, bidirectional=bidirectional)

        # 如果是双向 LSTM，则隐藏状态的维度需要乘以 2
        self.fc = nn.Linear(hidden_size * 2 if bidirectional else hidden_size, output_size)

    def forward(self, x):
        # x.shape: [batch_size, seq_len, input_size]

        # LSTM 的输出 (output, (h_n, c_n))
        lstm_out, (h_n, c_n) = self.lstm(x)

        # 取 LSTM 输出的最后一个时间步的隐层状态
        # lstm_out.shape: [batch_size, seq_len, hidden_size * 2]  (如果是双向 LSTM)
        # h_n.shape: [num_layers * 2, batch_size, hidden_size] (如果是双向 LSTM)
        # 取最后一层的输出
        if self.lstm.bidirectional:
            # 双向 LSTM, 需要拼接正向和反向的最后一层
            last_hidden_state = torch.cat((h_n[-2, :, :], h_n[-1, :, :]), dim=-1)  # 拼接正向和反向的最后一层
        else:
            # 正常的单向 LSTM, 取最后一层的输出
            last_hidden_state = h_n[-1]

        # 通过全连接层映射到最终输出
        out = self.fc(last_hidden_state)

        return out







