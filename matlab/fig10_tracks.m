clear; S = tsp_style(); d = tsp_data('fig10_tracks');
[fig, ax] = tsp_figure(5.95, 5.88);
set(ax,'Position',[0.19 0.18 0.77 0.77]);
fp = get(fig, 'Position'); ap = get(ax, 'Position');
xr = [-0.90 0.90];
yr = diff(xr) * (ap(4) * fp(4)) / (ap(3) * fp(3));
yl = [-yr / 2, yr / 2] + 0.04;
h = gobjects(1, 3);
for j = 1:size(d.ex, 2)
    k = find(~isnan(d.ex(:, j))); k = k(1:4:end);
    he = plot(ax, d.ex(k, j) / 1e3, d.ey(k, j) / 1e3, 'o', 'Color', S.c_ours, 'MarkerSize', 3.0, 'LineWidth', 0.65, 'LineStyle', 'none');
    if j == 1, h(2) = he; end
end
for j = 1:size(d.tx, 2)
    k = find(~isnan(d.tx(:, j)));
    hh = plot(ax, d.tx(k, j) / 1e3, d.ty(k, j) / 1e3, '-', 'Color', 'k', 'LineWidth', 0.9);
    hs = plot(ax, d.tx(k(1), j) / 1e3, d.ty(k(1), j) / 1e3, 's', 'Color', 'k', 'MarkerFaceColor', 'k', 'MarkerSize', S.ms - 1.7, 'LineStyle', 'none');
    u = [d.tx(k(end), j) - d.tx(k(1), j), d.ty(k(end), j) - d.ty(k(1), j)]; u = u / norm(u);
    text(d.tx(k(1), j) / 1e3 - 0.108 * u(1), d.ty(k(1), j) / 1e3 - 0.108 * u(2), sprintf('%d', j), 'Parent', ax, 'FontName', S.en, 'FontSize', S.fs, ...
         'Color', 'k', 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle');
    if j == 1, h(1) = hh; h(3) = hs; end
end
set(ax, 'XLim', xr, 'YLim', yl, 'XTick', -0.8:0.4:0.8, 'YTick', -0.8:0.4:0.8);
tsp_labels(ax, '', '{\itx} (km)', '', '{\ity} (km)');
tsp_legend(ax, h, {tsp_txt('真实航迹'), tsp_txt('估计航迹'), tsp_txt('航迹起点')}, 'northeast');
tsp_export(fig, 'fig10_tracks');
