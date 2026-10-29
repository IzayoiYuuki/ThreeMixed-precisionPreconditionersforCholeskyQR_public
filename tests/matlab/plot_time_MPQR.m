function plot_time_MPQR(timeOnly)
% Pass true to regenerate only the timebars from out_fig34_timebar.csv.

if nargin < 1
    timeOnly = false;
end

close all;
rng(0);

%% Plot styles

algorithmMarks = ["-x", "-o", "-p", "-<", "-+", "->", "-s", "-d", "-^", "-v", "-h"];
algorithmColors = {[65,105,225]/255, [255,165,0]/255, [0,150,136]/255, ...
    [255,105,180]/255, [60,179,113]/255, [128,128,0]/255, ...
    [178,34,34]/255, [0,139,139]/255, [105,105,105]/255, [123,104,238]/255, [139,69,19]/255};

componentNames = {"\(X^{\top}X\)", "\(L^{\top}L\)", "Sketching", ...
    "Binary32 factorizations", "Binary64 factorizations", "\(XR^{-1}\)", ...
    "Accumulate \(R\)", "Other"};
componentColors = [95,105,225; 0,0,250; 255,165,0; 255,105,180; ...
    148,0,211; 60,179,113; 128,128,0; 105,105,105] / 255;

algorithmOrder = {'SCQR'
                  'mpSCQR'
                  'mpEVDQR'
                  'LUCQR'
                  'mpLUCQR'
                  'mpHQR'
                  'RCQR_Sign'
                  'mpRCQR_Sign'
                  'RCQR_Gaussian'
                  'mpRCQR_Gaussian'};

algorithmNames = {'SCQR'
                  'mpSCQR'
                  'mpEVDQR'
                  'LUCQR'
                  'mpLUCQR'
                  'mpHQR'
                  'RCQR (sparse sign)'
                  'mpRCQR (sparse sign)'
                  'RCQR (Gaussian)'
                  'mpRCQR (Gaussian)'};

%% Read and organize data

% out_fig34_timebar.csv supplies both timings and their convergence histories.
% out_fig1_5iter.csv supplies the separate condition-number scan for Figure 1.
[timeTable, condTable, targetKappa, conditionData] = ...
    parse_MPQR_output('out_fig34_timebar.csv', 'out_fig1_5iter.csv', ...
        algorithmOrder, timeOnly);

conditionAlgorithms = algorithmOrder( ...
    ismember(algorithmOrder, fieldnames(conditionData)));

conditionAlgorithmNames = algorithmNames(ismember(algorithmOrder, conditionAlgorithms));

%% Runtime to convergence: stacked bar chart, tol = 10
% Paper Figure 3 (Section 4.3, p. 16).
% Data: out_fig34_timebar.csv, averaging repeats 2--5 and omitting the first run.
% Convergence uses the same log; condition/error diagnostic timings are excluded.

kappatolerance = 10; % Stop at the first iteration with kappa < kappatolerance.

[algorithms, time, iterationCounts] = ...
    summarize_MPQR_time(timeTable, condTable, algorithmOrder, ...
        numel(componentNames), kappatolerance);
timeAlgorithmNames = algorithmNames(ismember(algorithmOrder, algorithms));

fTime = plot_runtime_breakdown(time, iterationCounts, timeAlgorithmNames, ...
    componentNames, componentColors, 'Tolerance: \(\kappa_2(Q_{\rm p}) < 10\)');
exportgraphics(fTime, './fig3_timebar_1e1.pdf', ...
    'ContentType', 'vector', 'BackgroundColor', 'none');
exportgraphics(fTime, './fig3_timebar_1e1.png', 'Resolution', 200);

%% Runtime to convergence: stacked bar chart, tol = 10^8
% Paper Figure 4 (Section 4.3, p. 17).
% Data: out_fig34_timebar.csv, with the same averaging and exclusions as Figure 3.

kappatolerance = 10^8; % Stop at the first iteration with kappa < kappatolerance.

[algorithms, time, iterationCounts] = ...
    summarize_MPQR_time(timeTable, condTable, algorithmOrder, ...
        numel(componentNames), kappatolerance);
timeAlgorithmNames = algorithmNames(ismember(algorithmOrder, algorithms));

fTime = plot_runtime_breakdown(time, iterationCounts, timeAlgorithmNames, ...
    componentNames, componentColors, 'Tolerance: \(\kappa_2(Q_{\rm p}) < 10^8\)');
exportgraphics(fTime, './fig4_timebar_1e8.pdf', ...
    'ContentType', 'vector', 'BackgroundColor', 'none');
exportgraphics(fTime, './fig4_timebar_1e8.png', 'Resolution', 200);

if timeOnly
    return;
end

%% Condition-number history for different n
% Paper Figure 2 (Section 4.2, p. 15).
% Data: out_fig2_condhist.csv; m = 1e6, target kappa(X) = 1e15,
% selecting n = 100, 500, 1000 and both mpSCQR shifts shown in the paper.

kappatolerance = 10; % Stop at the first iteration with kappa < kappatolerance.

sizeAlgorithmOrder = {'SCQR'
                      'mpSCQR(1e-6)'
                      'mpSCQR(1e-5)'
                      'mpEVDQR'
                      'LUCQR'
                      'mpLUCQR'
                      'mpHQR'
                      'RCQR_Sign'
                      'mpRCQR_Sign'
                      'RCQR_Gaussian'
                      'mpRCQR_Gaussian'};

sizeAlgorithmNames = {'SCQR'
                      'mpSCQR ($s=10^{-6}$)'
                      'mpSCQR ($s=10^{-5}$)'
                      'mpEVDQR'
                      'LUCQR'
                      'mpLUCQR'
                      'mpHQR'
                      'RCQR (sparse sign)'
                      'mpRCQR (sparse sign)'
                      'RCQR (Gaussian)'
                      'mpRCQR (Gaussian)'};

sizeN = [100, 500, 1000];
sizeConditionData = parse_size_condition_history( ...
    'out_fig2_condhist.csv', sizeN, sizeAlgorithmOrder);

fCondSize = figure('Units', 'centimeters', 'Position', [2, 2, 20, 16]);
condSizeLayout = tiledlayout(fCondSize, 2, 2, ...
    'TileSpacing', 'compact', 'Padding', 'compact');

legendHandles = gobjects(numel(sizeAlgorithmOrder), 1);

for k = 1:numel(sizeN)
    ax = nexttile(condSizeLayout, k);
    data = sizeConditionData{k};

    for i = 1:numel(sizeAlgorithmOrder)
        algorithm = sizeAlgorithmOrder{i};
        y = data.(algorithm);

        % Keep the first point below the tolerance; hide later iterations.
        convergenceIndex = find(y < kappatolerance, 1, 'first');
        if ~isempty(convergenceIndex) && convergenceIndex < numel(y)
            y(convergenceIndex+1:end) = NaN;
        end

        h = semilogy(ax, data.Sweep, y, ...
            algorithmMarks(i), 'Color', algorithmColors{i}, ...
            'LineWidth', 1.5, 'MarkerSize', 5);

        hold(ax, 'on');

        if k == 1
            legendHandles(i) = h;
        end
    end

    % Figure 2 shows both criteria, independently of the curve cutoff above.
    yline(10^1, '--', 'LineWidth', 1.5);
    yline(10^8, '--', 'LineWidth', 1.5);

    hold(ax, 'off');
    grid(ax, 'on');
    box(ax, 'on');
    title(ax, sprintf('$n=%d$', sizeN(k)), ...
        'Interpreter', 'latex', 'FontSize', 15);
    xlabel(ax, 'Iterations', 'Interpreter', 'latex');
    ylabel(ax, '\(\kappa_2(Q_{\rm p})\)', 'Interpreter', 'latex');
    xticks(ax, data.Sweep);
    set(ax, 'TickLabelInterpreter', 'latex', 'FontSize', 14);
end

% Use the lower-right tile only for the common legend.
axLegend = nexttile(condSizeLayout, 4);
axis(axLegend, 'off');
lgd = legend(axLegend, legendHandles, sizeAlgorithmNames, ...
    'Interpreter', 'latex', 'FontSize', 14, ...
    'Location', 'none', 'NumColumns', 1);
% MATLAB has no 'center' legend location. Center the legend manually
% inside the otherwise empty lower-right tile.
drawnow;
lgd.Units = 'normalized';
tilePos = axLegend.Position;
lgd.Position(1) = tilePos(1) + (tilePos(3) - lgd.Position(3)) / 2;
lgd.Position(2) = tilePos(2) + (tilePos(4) - lgd.Position(4)) / 2;

exportgraphics(fCondSize, './fig2_condhist.pdf', ...
    'ContentType', 'vector', 'BackgroundColor', 'none');

%% Condition number versus test-matrix condition number
% Paper Figure 1 (Section 4.1, p. 13).
% Data: out_fig1_5iter.csv; m = 1e6, n = 100, target kappa(X) = 10.^(0:15).
% Show the initial condition number and iterations 1--5 for each algorithm.

% Draw all algorithms together in a 3-by-4 layout.
fCond = figure('Units', 'centimeters', 'Position', [2, 2, 26, 17]);

condLayout = tiledlayout(fCond, 3, 4, ...
    'TileSpacing', 'compact', 'Padding', 'compact');

for i = 1:numel(conditionAlgorithms)
    algorithm = conditionAlgorithms{i};
    values = conditionData.(algorithm);

    ax = nexttile(condLayout);

    for sweep = 0:min(5, size(values,2)-1)
        loglog(ax, targetKappa, values(:,sweep+1), ...
               algorithmMarks(sweep+1), 'Color', algorithmColors{sweep+1}, ...
               'LineWidth', 1.5, 'MarkerSize', 5);
        hold(ax, 'on');
    end

    hold(ax, 'off');
    grid(ax, 'on');
    box(ax, 'on');

    title(ax, conditionAlgorithmNames{i}, ...
        'Interpreter', 'latex', 'FontSize', 13);

    yticks(ax, 10.^(0:3:floor(log10(max(targetKappa)))));
    ylim(ax, [min(targetKappa), max(targetKappa)]);
    xticks(ax, 10.^(0:3:floor(log10(max(targetKappa)))));
    xlim(ax, [min(targetKappa), max(targetKappa)]);

    set(ax, 'TickLabelInterpreter', 'latex', 'FontSize', 11, 'LineWidth', 0.8);
end

xlabel(condLayout, '\(\kappa_2(X)\)', 'Interpreter', 'latex', 'FontSize', 15);
ylabel(condLayout, '\(\kappa_2(Q_{\rm p})\)', 'Interpreter', 'latex', 'FontSize', 15);

exportgraphics(fCond, './fig1_5iter.pdf', ...
    'ContentType', 'vector', 'BackgroundColor', 'none');

% Figure 1's common legend, exported separately for the paper layout.
% These are legend handles only; no additional numerical data are read.
fCondLgd = figure('Units', 'centimeters', 'Position', [2, 2, 20, 2.2], 'Color', 'w');

axLgd = axes(fCondLgd, 'Position', [0, 0, 1, 1], 'Visible', 'off');

hold(axLgd, 'on');

legendHandles = gobjects(6, 1);

for sweep = 0:5
    legendHandles(sweep+1) = plot(axLgd, nan, nan, ...
        algorithmMarks(sweep+1), 'Color', algorithmColors{sweep+1}, ...
        'LineWidth', 1.5, 'MarkerSize', 5);
end

lgdNames = compose('%d iters ', 0:5);

lgd = legend(axLgd, legendHandles, lgdNames, 'Interpreter', 'latex', ...
    'Orientation', 'horizontal', 'NumColumns', 6, 'FontSize', 12, ...
    'Units', 'normalized', 'Position', [0.12, 0.2, 0.73, 0.40]);

exportgraphics(fCondLgd, './fig1_5iter_legend.pdf', ...
    'ContentType', 'vector', 'BackgroundColor', 'none');


end


%% Local functions

function fTime = plot_runtime_breakdown(time, iterationCounts, ...
    timeAlgorithmNames, componentNames, componentColors, plotTitle)
% Draw the shared runtime chart with the same layout for both tolerances.

fTime = figure('Units', 'centimeters', 'Position', [2, 2, 28, 12]);
barHandles = bar(time, 'stacked');
for i = 1:numel(barHandles)
    barHandles(i).FaceColor = componentColors(i,:);
end

% Label each bar with the number of iterations used in the time sum.
barTops = sum(time, 2);
yOffset = 0.025 * max(barTops);
hold on;
for i = 1:numel(iterationCounts)
    if ~isnan(iterationCounts(i))
        text(i, barTops(i) + yOffset, ...
            sprintf('%d iters', iterationCounts(i)), ...
            'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'bottom', ...
            'Interpreter', 'latex', 'FontSize', 15);
    end
end
hold off;
ylim([0, max(barTops) + 4*yOffset]);
grid on;

set(gca, 'XTick', 1:numel(iterationCounts), 'XTickLabel', timeAlgorithmNames, ...
    'TickLabelInterpreter', 'latex', 'FontSize', 15);
xtickangle(25);
ylabel('Time (ms)', 'Interpreter', 'latex');
title(plotTitle, 'Interpreter', 'latex', 'FontSize', 17);
legend(barHandles, componentNames, 'Interpreter', 'latex', ...
    'FontSize', 17, 'Location', 'eastoutside');

end


function [timeTable, condTable, targetKappa, conditionData] = ...
    parse_MPQR_output(timeFilename, condFilename, algorithmOrder, timeOnly)
% Average timing runs and collect condition histories in plotting order.

raw = read_MPQR_csv(timeFilename);

% Omit the first run from both the timing and condition-number averages.
selected = raw.Repeat >= 2 & ismember(raw.Algorithm, algorithmOrder);
rawTime = raw(selected & strcmp(raw.RecordType, 'timing'), ...
    {'Algorithm','Sweep','Step','Value'});
rawTime.Properties.VariableNames{'Value'} = 'Time_ms';
if isempty(rawTime)
    error('No timing data for repeats 2 and later in %s.', timeFilename);
end
timeTable = groupsummary(rawTime, {'Algorithm','Sweep','Step'}, 'mean', 'Time_ms');
timeTable.GroupCount = [];
timeTable.Properties.VariableNames{'mean_Time_ms'} = 'Time_ms';

rawCond = raw(selected & strcmp(raw.RecordType, 'condition'), ...
    {'Algorithm','Sweep','Value'});
rawCond.Properties.VariableNames{'Value'} = 'ConditionNumber';
avgCond = groupsummary(rawCond, {'Algorithm','Sweep'}, 'mean', 'ConditionNumber');
avgCond.GroupCount = [];
avgCond.Properties.VariableNames{'mean_ConditionNumber'} = 'ConditionNumber';

sweeps = unique(avgCond.Sweep);
condTable = table(sweeps, 'VariableNames', {'Sweep'});
presentAlgorithms = unique(avgCond.Algorithm, 'stable');
orderedAlgorithms = algorithmOrder(ismember(algorithmOrder, presentAlgorithms));
for j = 1:numel(orderedAlgorithms)
    rows = strcmp(avgCond.Algorithm, orderedAlgorithms{j});
    [~, locations] = ismember(avgCond.Sweep(rows), sweeps);
    values = nan(numel(sweeps), 1);
    values(locations) = avgCond.ConditionNumber(rows);
    condTable.(orderedAlgorithms{j}) = values;
end

targetKappa = [];
conditionData = struct();
if timeOnly
    return;
end

raw = read_MPQR_csv(condFilename);
raw = raw(strcmp(raw.RecordType, 'condition') & ...
    ismember(raw.Algorithm, algorithmOrder), :);
Kappa = raw.TargetKappa;
HistoryAlgorithm = raw.Algorithm;
HistorySweep = raw.Sweep;
HistoryCondition = raw.Value;
if isempty(raw)
    error('No condition-number history found in %s.', condFilename);
end

[targetKappa, ~, kappaIndex] = unique(Kappa, 'sorted');
conditionData = struct();
presentAlgorithms = unique(HistoryAlgorithm, 'stable');
orderedAlgorithms = algorithmOrder(ismember(algorithmOrder, presentAlgorithms));
for j = 1:numel(orderedAlgorithms)
    rows = strcmp(HistoryAlgorithm, orderedAlgorithms{j});
    values = nan(numel(targetKappa), max(HistorySweep(rows)) + 1);
    linearIndex = sub2ind(size(values), kappaIndex(rows), HistorySweep(rows) + 1);
    values(linearIndex) = HistoryCondition(rows);
    conditionData.(orderedAlgorithms{j}) = values;
end

end


function [algorithms, time, iterationCounts] = ...
    summarize_MPQR_time(timeTable, condTable, algorithmOrder, nComponents, targetCondition)
% Sum component times through the first sweep below the target condition.

presentAlgorithms = unique(timeTable.Algorithm, 'stable');
algorithms = algorithmOrder(ismember(algorithmOrder, presentAlgorithms));
time = zeros(numel(algorithms), nComponents);
iterationCounts = nan(numel(algorithms), 1);

for i = 1:numel(algorithms)
    algorithm = algorithms{i};
    rows = strcmp(timeTable.Algorithm, algorithm);
    maxSweep = max(timeTable.Sweep(rows));

    if ismember(algorithm, condTable.Properties.VariableNames)
        convergenceIndex = find(condTable.(algorithm) < targetCondition, 1, 'first');
    else
        convergenceIndex = [];
    end

    % If the target is never reached, include all recorded sweeps and leave
    % the iteration label unset (NaN), as in the original figures.
    if isempty(convergenceIndex)
        convergedSweep = maxSweep;
    else
        convergedSweep = condTable.Sweep(convergenceIndex);
        iterationCounts(i) = convergedSweep;
    end

    selectedRows = find(rows & timeTable.Sweep <= convergedSweep & ...
        ~contains(timeTable.Step, 'cond(X)') & ...
        ~contains(timeTable.Step, 'relative reconstruction error'));

    for row = selectedRows.'
        componentIndex = runtime_component_index(timeTable.Step{row});
        time(i, componentIndex) = time(i, componentIndex) + timeTable.Time_ms(row);
    end
end

end


function sizeConditionData = parse_size_condition_history(filename, requestedN, algorithmOrder)
% Read each requested matrix size directly from the long-form CSV records.

raw = read_MPQR_csv(filename);
raw = raw(strcmp(raw.RecordType, 'condition') & ...
    ismember(raw.Algorithm, algorithmOrder), :);
sizeConditionData = cell(numel(requestedN), 1);

for k = 1:numel(requestedN)
    data = raw(raw.N == requestedN(k), :);
    if isempty(data)
        error('No condition-number history found for n=%d in %s.', ...
            requestedN(k), filename);
    end
    sweeps = unique(data.Sweep, 'sorted');
    sizeConditionData{k} = table(sweeps, 'VariableNames', {'Sweep'});
    for j = 1:numel(algorithmOrder)
        name = algorithmOrder{j};
        rows = strcmp(data.Algorithm, name);
        if ~any(rows)
            error('Missing algorithm for n=%d: %s', requestedN(k), name);
        end
        [algorithmSweeps, order] = sort(data.Sweep(rows));
        if ~isequal(algorithmSweeps, sweeps)
            error('Inconsistent sweep indices for n=%d in %s.', ...
                requestedN(k), filename);
        end
        values = data.Value(rows);
        sizeConditionData{k}.(name) = values(order);
    end
end

end


function data = read_MPQR_csv(filename)
% Fix the column types even when all Step fields are empty or values are NaN.

expectedColumns = {'RecordType','M','N','TargetKappa','Repeat', ...
    'Algorithm','Sweep','Step','Value'};
options = detectImportOptions(filename, 'FileType', 'text', 'Delimiter', ',');
if ~isequal(options.VariableNames, expectedColumns)
    error('Unexpected CSV columns in %s.', filename);
end
options = setvartype(options, {'RecordType','Algorithm','Step'}, 'char');
options = setvartype(options, ...
    {'M','N','TargetKappa','Repeat','Sweep','Value'}, 'double');
data = readtable(filename, options);

end


function componentIndex = runtime_component_index(step)
% Map CUDA step labels to the stacked-bar components defined above.

% Classify the two common update steps first because their explanatory text
% may mention factors used by the preconditioner.
if contains(step, 'X = X/Rtilde')
    componentIndex = 6;
elseif contains(step, 'R = Rtilde*R')
    componentIndex = 7;
elseif contains(step, 'X^T X')
    componentIndex = 1;
elseif contains(step, 'L^T L')
    componentIndex = 2;
elseif contains(step, 'S*X') || contains(step, 'SpMM') || contains(step, 'SpMV')
    componentIndex = 3;
elseif contains(step, 'FP64 LU')
    componentIndex = 5;
elseif contains(step, 'LU') || contains(step, 'Householder QR')
    componentIndex = 4;
elseif contains(step, 'Cholesky') || ...
        contains(step, 'eigendecomposition') || contains(step, 'QR')
    componentIndex = 5;
else
    componentIndex = 8;
end

end
