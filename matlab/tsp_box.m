function tsp_box(ax, xc, yc, w, h, str)

S = tsp_style();
rectangle('Parent', ax, 'Position', [xc - w / 2, yc - h / 2, w, h], 'EdgeColor', 'k', 'FaceColor', 'w', 'LineWidth', 0.7);
text(xc, yc, str, 'Parent', ax, 'FontName', S.en, 'FontSize', S.fs, 'Color', 'k', ...
     'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle');
end
