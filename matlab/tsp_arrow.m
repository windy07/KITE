function tsp_arrow(ax, xs, ys)

plot(ax, xs, ys, '-', 'Color', 'k', 'LineWidth', 0.7);
dx = xs(end) - xs(end - 1); dy = ys(end) - ys(end - 1); n = hypot(dx, dy); ux = dx / n; uy = dy / n;
len = 0.20; hw = 0.07;
bx = xs(end) - len * ux; by = ys(end) - len * uy;
patch('Parent', ax, 'XData', [xs(end), bx - hw * uy, bx + hw * uy], 'YData', [ys(end), by + hw * ux, by - hw * ux], ...
      'FaceColor', 'k', 'EdgeColor', 'k', 'LineWidth', 0.5);
end
