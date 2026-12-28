clear; S = tsp_style(); d = tsp_data('fig11_gospa_t');
[fig, ax] = tsp_figure(4.5, 4.04);

S.ms = 3.2; S.lw = 0.83;
set(ax, 'Position', [0.238 0.229 0.718 0.715], 'FontSize', 7.5);
mk = 1:6:60;
h = gobjects(1, 6);
h(6) = tsp_curve(ax, d.frame, d.plotdp, mk, S.m_pdp, S.c_pdp, S, 'w');
h(5) = tsp_curve(ax, d.frame, d.dpa4,   mk + 1, S.m_dp,  S.c_dp,  S, 'none');
h(4) = tsp_curve(ax, d.frame, d.epf,    mk + 2, S.m_epf, S.c_epf, S, 'w');
h(3) = tsp_curve(ax, d.frame, d.member, mk + 3, S.m_mb,  S.c_mb,  S, 'w');
h(2) = tsp_curve(ax, d.frame, d.bp,     mk + 4, S.m_bp,  S.c_bp,  S, 'w');
h(1) = tsp_curve(ax, d.frame, d.kite,   mk + 5, S.m_ours, S.c_ours, S, 'w');
set(ax, 'XLim', [0 60], 'XTick', 0:20:60, 'YLim', [-5 120], 'YTick', 0:40:120);
tsp_labels(ax, '帧序号', '', '', 'GOSPA (m)');
set([ax.XLabel,ax.YLabel],'FontSize',8);
tsp_export(fig, 'fig11_gospa_t');
