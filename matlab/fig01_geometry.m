clear; S = tsp_style(); d = tsp_data('fig01_geometry');
[fig, ax] = tsp_figure(8.35, 6.95);
fp = get(fig, 'Position'); ap = get(ax, 'Position');
xr = [-2.6 2.6];
yr = diff(xr) * (ap(4) * fp(4)) / (ap(3) * fp(3));
yl = [-yr / 2, yr / 2] - 0.30;
r = d.roi;
h = gobjects(1, 3);
h(3) = plot(ax, r(1, [1 2 2 1 1]), r(2, [1 1 2 2 1]), '-', 'Color', S.c_ours, 'LineWidth', S.lw);
h(1) = plot(ax, d.tx(:, 1), d.tx(:, 2), '^', 'Color', 'k', 'MarkerFaceColor', 'k', 'MarkerSize', S.ms + 1, 'LineStyle', 'none');
h(2) = plot(ax, d.rx(:, 1), d.rx(:, 2), 's', 'Color', S.c_bp, 'MarkerFaceColor', S.c_bp, 'MarkerSize', S.ms + 0.5, 'LineStyle', 'none');
for m = 1:size(d.tx, 1)
    text(d.tx(m, 1) + 0.13, d.tx(m, 2) + 0.10, sprintf('%d', m), 'Parent', ax, 'FontName', S.en, 'FontSize', S.fs, 'Color', 'k');
end
for n = 1:size(d.rx, 1)
    text(d.rx(n, 1) + 0.13, d.rx(n, 2) + 0.10, sprintf('%d', n), 'Parent', ax, 'FontName', S.en, 'FontSize', S.fs, 'Color', S.c_bp);
end
set(ax, 'XLim', xr, 'YLim', yl, 'XTick', -2:1:2, 'YTick', -2:1:2);
tsp_labels(ax, '', '{\itx} (km)', '', '{\ity} (km)');
tsp_legend(ax, h, {tsp_txt('外辐射源'), tsp_txt('接收站'), tsp_txt('监视区域')}, 'south', 3);
tsp_export(fig, 'fig01_geometry');
