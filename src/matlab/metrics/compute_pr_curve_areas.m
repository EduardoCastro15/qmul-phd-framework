function area = compute_pr_curve_areas(labels, scores, ap)
% Integrate each run exactly on a common recall grid for later averaging.
    edges = linspace(0, 1, 201)';
    [recall, precision, ~, historical] = perfcurve( ...
        labels(:)', scores(:)', 1, 'XCrit', 'reca', 'YCrit', 'prec');
    recall = recall(:);
    precision = precision(:);

    % The first perfcurve row represents rejecting all links.
    ap_recall = [0; recall(2:end)];
    ap_precision = precision(2:end);
    ap_bins = integrate_bins(ap_recall, ap_precision, ap_precision, edges);

    finite = isfinite(recall) & isfinite(precision);
    valid_recall = recall(finite);
    valid_precision = precision(finite);
    historical_bins = integrate_bins( ...
        valid_recall, valid_precision(1:end-1), valid_precision(2:end), edges);
    first_bins = diff(min(edges, valid_recall(1))) * valid_precision(1);
    if ~isfinite(ap) || ~isfinite(historical) || ...
            abs(sum(ap_bins) - ap) > 1e-12 || ...
            abs(sum(historical_bins) - historical) > 1e-12
        error('WLNM:PRCurveAreaMismatch', 'The recall bins do not reproduce the run metrics.');
    end
    area = [ap_bins'; historical_bins'; first_bins'];
end

function area = integrate_bins(recall, left_height, right_height, edges)
    width = diff(recall);
    keep = width > 0;
    if ~any(keep)
        area = zeros(numel(edges) - 1, 1);
        return;
    end
    left_edge = recall(1:end-1);
    right_edge = recall(2:end);
    left_edge = left_edge(keep);
    right_edge = right_edge(keep);
    width = width(keep);
    left_height = left_height(keep);
    right_height = right_height(keep);
    cumulative = [0; cumsum(width .* (left_height + right_height) / 2)];
    x = min(max(edges, left_edge(1)), right_edge(end));
    interval = discretize(x, [left_edge(1); right_edge]);
    dx = x - left_edge(interval);
    slope = (right_height - left_height) ./ width;
    integral = cumulative(interval) + left_height(interval) .* dx + slope(interval) .* dx.^2 / 2;
    area = diff(integral);
end
