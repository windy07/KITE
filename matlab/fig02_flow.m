clear; S = tsp_style();
W = 8.8; H = 7.9;
fig = figure('Visible', 'off', 'Color', 'w', 'Units', 'centimeters', 'Position', [2 2 W H], ...
             'PaperUnits', 'centimeters', 'PaperSize', [W H], 'PaperPosition', [0 0 W H]);
ax = axes('Parent', fig, 'Units', 'normalized', 'Position', [0 0 1 1], 'XLim', [0 W], 'YLim', [0 H], 'Visible', 'off');
hold(ax, 'on');
xm = 3.55; bw = 4.9; bh = 0.72;
y = [6.35 5.20 4.05 2.90 1.75];
txt = {tsp_txt('已确认航迹的更新与终止'), tsp_txt('回波扣除与距离–多普勒谱计算'), tsp_txt('短时窗多站积累搜索'), ...
       tsp_txt('序贯似然比积累（历史观测回溯）'), tsp_txt('航迹确认')};
for k = 1:5
    tsp_box(ax, xm, y(k), bw, bh, txt{k});
end

text(xm, 7.50, tsp_txt('第', ' {\itt} ', '帧观测'), 'Parent', ax, 'FontName', S.en, 'FontSize', S.fs, 'Color', 'k', 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle');
tsp_arrow(ax, [xm xm], [7.28 y(1) + bh / 2]);
for k = 1:4
    tsp_arrow(ax, [xm xm], [y(k) - bh / 2, y(k + 1) + bh / 2]);
end
tsp_arrow(ax, [xm xm], [y(5) - bh / 2, 0.72]);
text(xm, 0.45, tsp_txt('航迹状态估计及标号'), 'Parent', ax, 'FontName', S.en, 'FontSize', S.fs, 'Color', 'k', 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle');

text(xm + 0.12, (y(3) + y(4)) / 2, tsp_txt('候选航迹'), 'Parent', ax, 'FontName', S.en, 'FontSize', S.fs, 'Color', 'k', 'HorizontalAlignment', 'left', 'VerticalAlignment', 'middle');
text(xm + 0.12, (y(4) + y(5)) / 2, tsp_txt('累积似然比'), 'Parent', ax, 'FontName', S.en, 'FontSize', S.fs, 'Color', 'k', 'HorizontalAlignment', 'left', 'VerticalAlignment', 'middle');

xb = 7.58; wb = 2.1; hb = 1.25; yb = 4.05;
tsp_box(ax, xb, yb, wb, hb, {tsp_txt('原始观测缓存'), tsp_txt('（最近', ' {\itH} ', '帧）')});
tsp_arrow(ax, [xm + 0.9, xb, xb], [7.50 7.50 yb + hb / 2]);
plot(ax, [xm + 0.9, xm + 0.95], [7.50 7.50], '-', 'Color', 'k', 'LineWidth', 0.7);
tsp_arrow(ax, [xb - wb / 2, xb - wb / 2 - 0.32, xb - wb / 2 - 0.32, xm + bw / 2], [yb + 0.30, yb + 0.30, y(2), y(2)]);
tsp_arrow(ax, [xb - wb / 2, xb - wb / 2 - 0.32, xb - wb / 2 - 0.32, xm + bw / 2], [yb - 0.30, yb - 0.30, y(4), y(4)]);

xl = 0.5;
tsp_arrow(ax, [xm - bw / 2, xl, xl, xm - bw / 2], [y(5), y(5), y(2), y(2)]);
text(xl - 0.10, (y(2) + y(5)) / 2, tsp_txt('新航迹'), 'Parent', ax, 'FontName', S.en, 'FontSize', S.fs, 'Color', 'k', ...
     'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', 'Rotation', 90);
tsp_export(fig, 'fig02_flow');
