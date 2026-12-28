clear; S = tsp_style(); d = tsp_data('fig12_card_t');
[fig, ax] = tsp_figure(4.5, 4.04);

S.ms = 3.2; S.lw = 0.83;
set(ax, 'Position', [0.238 0.229 0.718 0.715], 'FontSize', 7.5);
mk = 1:6:60;
h = gobjects(1, 7);
h(7) = tsp_curve(ax, d.frame, d.plotdp, mk, S.m_pdp, S.c_pdp, S, 'w');
h(6) = tsp_curve(ax, d.frame, d.dpa4,   mk + 1, S.m_dp,  S.c_dp,  S, 'none');
h(5) = tsp_curve(ax, d.frame, d.epf,    mk + 2, S.m_epf, S.c_epf, S, 'w');
h(4) = tsp_curve(ax, d.frame, d.member, mk + 3, S.m_mb,  S.c_mb,  S, 'w');
h(3) = tsp_curve(ax, d.frame, d.bp,     mk + 4, S.m_bp,  S.c_bp,  S, 'w');
h(2) = plot(ax, d.frame, d.truth, '--', 'Color', S.c_theory, 'LineWidth', S.lw + 0.3);
h(1) = tsp_curve(ax, d.frame, d.kite,   mk + 5, S.m_ours, S.c_ours, S, 'w');
set(ax, 'XLim', [0 60], 'XTick', 0:20:60, 'YLim', [-0.25 6.5], 'YTick', 0:2:6);
tsp_labels(ax, '帧序号', '', '平均航迹数', '');
set([ax.XLabel,ax.YLabel],'FontSize',8);
names = {tsp_txt('所提方法'), tsp_txt('真实目标数'), tsp_txt('', 'BP-TBD'), tsp_txt('', 'MeMBer-TBD'), tsp_txt('', 'EPF-TBD'), tsp_txt('', 'DP-TBD'), tsp_txt('', 'Plot-DP')};

[fl, al] = tsp_figure(9.4, 1.18);
set(al, 'Position', [0 0 1 1], 'Visible', 'off');
tsp_legend(al, h, names, 'north', 4);
tsp_export(fl, 'multi_legend');
tsp_export(fig, 'fig12_card_t');
