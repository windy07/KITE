here = fileparts(mfilename('fullpath')); addpath(here);
list = {'fig01_geometry', 'fig02_flow', 'fig04_backtrack', 'fig05_pinit', 'fig06_delay', 'fig07_history', 'fig08_accum', ...
        'fig09_threshold', 'fig10_tracks', 'fig11_gospa_t', 'fig12_card_t'};
for k = 1:numel(list)
    tsp_run(fullfile(here, [list{k} '.m']));
end
fprintf('全部 %d 幅图已导出到 %s\n', numel(list), fullfile(here, 'out'));
fid = fopen(fullfile(here, 'out', 'export_info.txt'), 'w');
who = ['MATLAB ' version];
fprintf(fid, '%s\n%s\n%d figures and one shared legend\n', who, datestr(now, 'yyyy-mm-dd HH:MM:SS'), numel(list));
fclose(fid);
