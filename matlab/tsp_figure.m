function [fig, ax, S] = tsp_figure(w, h)

S = tsp_style();
if nargin < 1 || isempty(w), w = S.w; end
if nargin < 2 || isempty(h), h = S.h; end
fig = figure('Visible', 'off', 'Color', 'w', 'Units', 'centimeters', 'Position', [2 2 w h], ...
             'PaperUnits', 'centimeters', 'PaperSize', [w h], 'PaperPosition', [0 0 w h]);
ax = axes('Parent', fig, 'Units', 'normalized', 'Position', [0.155 0.185 0.808 0.775]);
set(ax, 'FontName', S.en, 'FontSize', S.fs, 'LineWidth', 0.6, 'Box', 'on', 'TickDir', 'in', ...
        'XColor', 'k', 'YColor', 'k');
hold(ax, 'on'); grid(ax, 'on');
set(ax, 'GridAlpha', 0.12);
end
