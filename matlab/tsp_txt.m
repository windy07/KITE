function s = tsp_txt(varargin)

S = tsp_style(); s = '';
for k = 1:nargin
    if isempty(varargin{k}), continue; end
    if mod(k, 2) == 1
        s = [s '\fontname{' S.zh '}' varargin{k}];
    else
        s = [s '\fontname{' S.en '}' varargin{k}];
    end
end
end
