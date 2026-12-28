function tsp_labels(ax, xzh, xen, yzh, yen)

S = tsp_style();
xlabel(ax, tsp_txt(xzh, xen), 'FontSize', S.fl, 'Color', 'k');
ylabel(ax, tsp_txt(yzh, yen), 'FontSize', S.fl, 'Color', 'k');
end
