function d = tsp_data(name)

d = load(fullfile(fileparts(mfilename('fullpath')), 'data', [name '.mat']));
end
