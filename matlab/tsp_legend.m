function tsp_legend(ax, h, names, loc, ncol)

S = tsp_style();
if nargin < 5 || isempty(ncol), ncol = 1; end
fig = get(ax, 'Parent');
fp = get(fig, 'Position');
ap = get(ax, 'Position');
W = ap(3) * fp(3);  H = ap(4) * fp(4);
n = numel(h);  nrow = ceil(n / ncol);
rowh = 0.35;
pad = 0.10;
samp = 0.62;
gap = 0.10;
colgap = 0.28;
marg = 0.10;
if ncol == 4
    samp = 0.53; colgap = 0.14; gap = 0.08;
end
tw = zeros(1, n);
for k = 1:n, tw(k) = text_width_cm(names{k}, S.fs); end
cw = zeros(1, ncol);
for c = 1:ncol
    idx = (c - 1) * nrow + (1:nrow);  idx = idx(idx <= n);
    cw(c) = samp + gap + max(tw(idx));
end
bw = sum(cw) + (ncol - 1) * colgap + 2 * pad;
bh = nrow * rowh + pad;
if bw > W - 2 * marg || bh > H - 2 * marg
    warning('tsp_legend:size', '图例 %.2f cm x %.2f cm 超出坐标区 %.2f cm x %.2f cm，请减少列数或缩短说明', bw, bh, W, H);
end
switch lower(loc)
    case 'northeast', x0 = W - marg - bw;  y0 = H - marg - bh;
    case 'northwest', x0 = marg;           y0 = H - marg - bh;
    case 'southeast', x0 = W - marg - bw;  y0 = marg;
    case 'southwest', x0 = marg;           y0 = marg;
    case 'north',     x0 = (W - bw) / 2;   y0 = H - marg - bh;
    case 'south',     x0 = (W - bw) / 2;   y0 = marg;
    case 'east',      x0 = W - marg - bw;  y0 = (H - bh) / 2;
    case 'west',      x0 = marg;           y0 = (H - bh) / 2;
    otherwise, error('tsp_legend: 未知的位置 %s', loc);
end
axl = axes('Parent', fig, 'Units', 'normalized', 'Position', ap, 'XLim', [0 W], 'YLim', [0 H], ...
           'Visible', 'off', 'Color', 'none');
hold(axl, 'on');
patch('Parent', axl, 'XData', [x0 x0+bw x0+bw x0], 'YData', [y0 y0 y0+bh y0+bh], ...
      'FaceColor', 'w', 'EdgeColor', 'k', 'LineWidth', 0.5);
for k = 1:n
    c = ceil(k / nrow);  r = k - (c - 1) * nrow;
    xc = x0 + pad + sum(cw(1:c-1)) + (c - 1) * colgap;
    yc = y0 + bh - pad / 2 - (r - 0.5) * rowh;
    ls = get(h(k), 'LineStyle');  mk = get(h(k), 'Marker');  col = get(h(k), 'Color');  lw = get(h(k), 'LineWidth');
    if ~strcmp(ls, 'none')
        plot(axl, [xc xc + samp], [yc yc], 'LineStyle', ls, 'Color', col, 'LineWidth', lw);
    end
    if ~strcmp(mk, 'none')
        plot(axl, xc + samp / 2, yc, 'LineStyle', 'none', 'Marker', mk, 'Color', col, 'LineWidth', lw, ...
             'MarkerSize', get(h(k), 'MarkerSize'), 'MarkerFaceColor', get(h(k), 'MarkerFaceColor'));
    end
    text(xc + samp + gap, yc, names{k}, 'Parent', axl, 'FontName', S.en, 'FontSize', S.fs, 'Color', 'k', ...
         'VerticalAlignment', 'middle', 'HorizontalAlignment', 'left');
end
end

function w = text_width_cm(s, fs)

t = regexprep(s, '\\fontname\{[^}]*\}', '');
t = regexprep(t, '\\[a-zA-Z]+', 'x');
t = regexprep(t, '[{}_^]', '');
b = double(t);
ncjk = sum(b > 255);
nup = sum(b >= 65 & b <= 90);
nlo = sum(b >= 97 & b <= 122);
ndg = sum(b >= 48 & b <= 57);
nsp = sum(b == 32);
other = sum(b < 128) - nup - nlo - ndg - nsp;
em = fs * 0.03528;
w = (ncjk + 0.72 * nup + 0.47 * nlo + 0.5 * ndg + 0.25 * nsp + 0.4 * other) * em;
end
