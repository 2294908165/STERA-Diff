from layers import *


class Guide_diff(nn.Module):
    def __init__(self, config, inputdim=1, target_dim=36, is_itp=False, graph_emb=True):
        super().__init__()
        self.channels = config["channels"]
        self.is_itp = is_itp
        self.graph_emb = graph_emb
        self.itp_channels = None
        if self.is_itp:
            self.itp_channels = config["channels"]
            self.itp_projection = Conv1d_with_init(inputdim - 1, self.itp_channels, 1)

            self.itp_modeling = GuidanceConstruct(channels=self.itp_channels, nheads=config["nheads"],
                                                  target_dim=target_dim,
                                                  order=2, include_self=True, device=config["device"],
                                                  is_adp=config["is_adp"],
                                                  adj_file=config["adj_file"], proj_t=config["proj_t"])
            self.cond_tem_projection = Conv1d_with_init(config["timeemb"], self.itp_channels, 1)
            self.cond_spa_projection = Conv1d_with_init(config["featureemb"], self.itp_channels, 1)

        self.diffusion_embedding = DiffusionEmbedding(
            num_steps=config["num_steps"],
            embedding_dim=config["diffusion_embedding_dim"],
        )
        self.device = config["device"]
        lap_emb = 64
        time_skip = 24
        if config["adj_file"] == 'AQI36':
            self.adj = get_adj_AQI36()
            lap_emb = 16
            time_skip = 36
            self.lap_mx = cal_lape_aqi(self.adj).to(self.device)
        elif config["adj_file"] == 'metr-la':
            self.adj = get_similarity_metrla(thr=0.1)
            self.lap_mx = cal_lape(self.adj).to(self.device)
        elif config["adj_file"] == 'pems-bay':
            self.adj = get_similarity_pemsbay(thr=0.1)
            self.lap_mx = cal_lape(self.adj).to(self.device)
        elif config["adj_file"] == 'pems04':
            self.adj = get_similarity_pems04(thr=0.1)
            self.lap_mx = cal_lape(self.adj).to(self.device)
        elif config["adj_file"] == 'pems08':
            self.adj = get_similarity_pems08(thr=0.1)
            self.lap_mx = cal_lape(self.adj).to(self.device)

        if self.graph_emb:
            self.spatial_embedding = LaplacianPE(lap_emb, lap_emb)
        self.support = compute_support_gwn(self.adj, device=config["device"])
        self.is_adp = config["is_adp"]
        if self.is_adp:
            node_num = self.adj.shape[0]
            self.nodevec1 = nn.Parameter(torch.randn(node_num, 10).to(self.device), requires_grad=True).to(self.device)
            self.nodevec2 = nn.Parameter(torch.randn(10, node_num).to(self.device), requires_grad=True).to(self.device)
            self.support.append([self.nodevec1, self.nodevec2])

        self.input_projection = Conv1d_with_init(inputdim, self.channels, 1)
        self.output_projection1 = Conv1d_with_init(self.channels, self.channels, 1)
        self.output_projection2 = Conv1d_with_init(self.channels, 1, 1)
        nn.init.zeros_(self.output_projection2.weight)

        diffusion_embedding_dim = config["diffusion_embedding_dim"]
        self.diffusion_projection = nn.Linear(diffusion_embedding_dim, self.channels)

        self.residual_layers = nn.ModuleList(
            [
                NoiseProject(
                    side_dim=config["side_dim"],
                    channels=self.channels,
                    diffusion_embedding_dim=config["diffusion_embedding_dim"],
                    nheads=config["nheads"],
                    target_dim=target_dim,
                    proj_t=config["proj_t"],
                    time_skip=time_skip,
                    is_adp=config["is_adp"],
                    device=config["device"],
                    adj_file=config["adj_file"],
                    is_cross_t=config["is_cross_t"],
                    is_cross_s=config["is_cross_s"],
                )
                for _ in range(config["layers"])
            ]
        )
        channels = self.channels
        self.ff_linear3 = nn.Linear(channels, channels * 2)
        self.ff_linear4 = nn.Linear(channels * 2, channels)
        self.norm3 = nn.GroupNorm(4, channels)
        self.ff_linear1 = nn.Linear(channels, channels * 2)
        self.ff_linear2 = nn.Linear(channels * 2, channels)
        self.norm2 = nn.GroupNorm(4, channels)

    def forward(self, x, side_info_t, side_info_s, diffusion_step, itp_x, cond_mask):
        if self.is_itp:
            x = torch.cat([x, itp_x], dim=1)
        B, inputdim, K, L = x.shape
        spa_emb = []
        spa_emb.append(side_info_s)
        if self.graph_emb:
            spa_x = self.spatial_embedding(self.lap_mx).expand(B, L, -1, -1).permute(0, 3, 2, 1)
            spa_emb.append(spa_x)
        side_info_s = torch.cat(spa_emb, dim=1)
        side_info = torch.cat([side_info_t, side_info_s], dim=1)
        x = x.reshape(B, inputdim, K * L)
        x = self.input_projection(x)
        x = F.relu(x)
        x = x.reshape(B, self.channels, K, L)

        if self.is_itp:
            itp_x = itp_x.reshape(B, inputdim - 1, K * L)
            itp_x = self.itp_projection(itp_x)
            itp_cond_info_t = side_info_t.reshape(B, -1, K * L)
        
            itp_cond_info_t = self.cond_tem_projection(itp_cond_info_t)
            itp_x_t = itp_x + itp_cond_info_t
            #tem_MLP
            y = F.relu(self.ff_linear1(itp_x_t.permute(0, 2, 1)))
            y = self.ff_linear2(y).permute(0, 2, 1)
            y = y + itp_x_t
            itp_x_t = self.norm2(y)

            itp_cond_info_s = side_info_s.reshape(B, -1, K * L)
            itp_cond_info_s = self.cond_spa_projection(itp_cond_info_s)
            itp_x_s = itp_x + itp_cond_info_s
            #spa_MLP
            y = F.relu(self.ff_linear3(itp_x_s.permute(0, 2, 1)))
            y = self.ff_linear4(y).permute(0, 2, 1)
            y = y + itp_x_s
            itp_x_s = self.norm3(y)
            y_attn_s, y_attn_t = self.itp_modeling(itp_x_t, itp_x_s, [B, self.itp_channels, K, L])


        diffusion_emb = self.diffusion_embedding(diffusion_step)
        diffusion_emb = self.diffusion_projection(diffusion_emb).unsqueeze(-1)  # (B,channel,1)
        # 原代码中累积跳跃连接的部分
        skip = []
        for i in range(len(self.residual_layers)):
            x, skip_connection, y_attn_t, y_attn_s = self.residual_layers[i](x, side_info, diffusion_emb, y_attn_s,
                                                                             y_attn_t, self.support)
            skip.append(skip_connection)  # 收集跳跃连接

        x = torch.sum(torch.stack(skip), dim=0) / math.sqrt(len(self.residual_layers))  # 融合跳跃连接
        x = x.reshape(B, self.channels, K * L)
        x = self.output_projection1(x)  # (B,channel,K*L)
        x = F.relu(x)
        x = self.output_projection2(x)  # (B,1,K*L)
        x = x.reshape(B, K, L)
        return x


class NoiseProject(nn.Module):
    def __init__(self, side_dim, channels, diffusion_embedding_dim, nheads, target_dim, proj_t, time_skip, order=2,
                 include_self=True,
                 device=None, is_adp=False, adj_file=None, is_cross_t=False, is_cross_s=True):
        super().__init__()

        self.cond_projection = Conv1d_with_init(side_dim, 2 * channels, 1)
        self.mid_projection = Conv1d_with_init(channels, 2 * channels, 1)
        self.output_projection = Conv1d_with_init(channels, 2 * channels, 1)

        self.forward_time = TemporalLearning(channels=channels, nheads=nheads, time_skip=time_skip, is_cross=is_cross_t)
        self.forward_feature = SpatialLearning(channels=channels, nheads=nheads, target_dim=target_dim,
                                               order=order, include_self=include_self, device=device, is_adp=is_adp,
                                               adj_file=adj_file, proj_t=proj_t, is_cross=is_cross_s)
        self.norm2 = nn.GroupNorm(4, channels)
        self.norm3 = nn.GroupNorm(4, channels)
        self.ff_linear1 = nn.Linear(channels, channels * 2)
        self.ff_linear2 = nn.Linear(channels * 2, channels)
        self.norm2 = nn.GroupNorm(4, channels)

    def forward(self, x, side_info, diffusion_emb, y_attn_s, y_attn_t, support):
        B, channel, K, L = x.shape
        base_shape = x.shape
        x = x.reshape(B, channel, K * L)
        y = x + diffusion_emb
        y1 = y
        y2, y_attn_t = self.forward_time(y, base_shape, y_attn_t)
        y3, y_attn_s = self.forward_feature(y, base_shape, support, y_attn_s)  # (B,channel,K*L)
        y_in2 = y2 + y3
        y = F.relu(self.ff_linear1(y_in2.permute(0, 2, 1)))
        y = self.ff_linear2(y).permute(0, 2, 1)
        y = y + y_in2
        y = self.norm2(y)
        y = y + y1
        y = self.norm3(y)
        y = self.mid_projection(y)  # (B,2*channel,K*L)

        _, side_dim, _, _ = side_info.shape
        side_info = side_info.reshape(B, side_dim, K * L)
        side_info = self.cond_projection(side_info)  # (B,2*channel,K*L)
        y = y + side_info

        gate, filter = torch.chunk(y, 2, dim=1)
        y = torch.sigmoid(gate) * torch.tanh(filter)  # (B,channel,K*L)
        y = self.output_projection(y)

        residual, skip = torch.chunk(y, 2, dim=1)  # 将输出拆分为残差和跳跃连接
        x = x.reshape(base_shape)
        residual = residual.reshape(base_shape)
        skip = skip.reshape(base_shape)

        return (x + residual) / math.sqrt(2.0), skip, y_attn_t, y_attn_s  # 残差连接
