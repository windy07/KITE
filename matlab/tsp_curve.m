function h = tsp_curve(ax, x, y, mk, marker, color, S, face)

x = x(:); y = y(:); mk = mk(mk >= 1 & mk <= numel(x));
plot(ax, x, y, '-', 'Color', color, 'LineWidth', S.lw);
if strcmp(face, 'none')
    plot(ax, x(mk), y(mk), marker, 'Color', color, 'LineWidth', S.lw, 'MarkerSize', S.ms, 'LineStyle', 'none');
    h = plot(ax, NaN, NaN, ['-' marker], 'Color', color, 'LineWidth', S.lw, 'MarkerSize', S.ms);
else
    plot(ax, x(mk), y(mk), marker, 'Color', color, 'LineWidth', S.lw, 'MarkerSize', S.ms, 'MarkerFaceColor', face, 'LineStyle', 'none');
    h = plot(ax, NaN, NaN, ['-' marker], 'Color', color, 'LineWidth', S.lw, 'MarkerSize', S.ms, 'MarkerFaceColor', face);
end
end
