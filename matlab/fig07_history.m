clear; S = tsp_style(); d = tsp_data('fig07_history');
[fig, ax] = tsp_figure();
h = gobjects(1, 5);
h(5) = plot(ax, d.frame, d.h8,       '-',  'Color', S.c_pdp, 'LineWidth', S.lw);
h(4) = plot(ax, d.frame, d.h16,      '-',  'Color', S.c_epf, 'LineWidth', S.lw);
h(3) = plot(ax, d.frame, d.h24,      '-',  'Color', S.c_mb,  'LineWidth', S.lw);
h(2) = plot(ax, d.frame, d.noreread, '--', 'Color', S.c_bp,  'LineWidth', S.lw);
h(1) = plot(ax, d.frame, d.full,     '-',  'Color', S.c_ours, 'LineWidth', S.lw + 0.3);

set(ax, 'XLim', [0 60], 'XTick', 0:10:60, 'YLim', [0 1.50], 'YTick', 0:0.2:1);
tsp_labels(ax, '目标出现后的帧数', '', '累积航迹起始概率', '');
names = {tsp_txt('完整回溯'), tsp_txt('不回溯'), tsp_txt('回溯至多', ' 24 ', '帧'), tsp_txt('回溯至多', ' 16 ', '帧'), tsp_txt('回溯至多', ' 8 ', '帧')};
tsp_legend(ax, h, names, 'north', 2);
tsp_export(fig, 'fig07_history');
