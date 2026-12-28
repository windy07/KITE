function tsp_export(fig, name)

out = fullfile(fileparts(mfilename('fullpath')), 'out');
if ~exist(out, 'dir'), mkdir(out); end
drawnow;
savefig(fig, fullfile(out, [name '.fig']));
exportgraphics(fig, fullfile(out, [name '.pdf']), 'ContentType', 'vector', 'BackgroundColor', 'white');
exportgraphics(fig, fullfile(out, [name '.png']), 'Resolution', 600, 'BackgroundColor', 'white');
close(fig);
fprintf('已导出 %s\n', name);
end
