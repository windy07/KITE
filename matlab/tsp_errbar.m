function tsp_errbar(ax, x, lo, hi, color)

for k = 1:numel(x)
    ends = x(k) + [-0.135 0.135];
    plot(ax, [ends NaN x(k) x(k) NaN ends], ...
        [lo(k) lo(k) NaN lo(k) hi(k) NaN hi(k) hi(k)], ...
        '-', 'Color', color, 'LineWidth', 0.65, 'HandleVisibility', 'off');
end
end
