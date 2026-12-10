function DigitApp
% DIGITAPP  Рисуваш цифра с мишката -> приложението познава коя е.
% Изисква digit_model.mat (създава се от train_model.m).

modelFile = fullfile(fileparts(mfilename('fullpath')), 'digit_model.mat');
if ~isfile(modelFile)
    error('Няма digit_model.mat. Първо пусни train_model.m');
end
M = load(modelFile);

%% Платно за рисуване: матрица 280x280, 0 = черно, 1 = бяло
S = 280;                         % размер на платното
R = 13;                          % радиус на "четката"
canvas = zeros(S);
[dx, dy] = meshgrid(-R:R);
brush = (dx.^2 + dy.^2) <= R^2;  % кръгла четка
drawing = false;
lastPt = [];

%% Прозорец
fig = uifigure('Name', 'Разпознаване на ръкописни цифри', ...
    'Position', [100 100 640 420]);

ax = uiaxes(fig, 'Position', [20 80 300 300]);
hImg = imagesc(ax, canvas);
colormap(ax, gray); clim(ax, [0 1]);
axis(ax, 'image'); ax.XTick = []; ax.YTick = [];
title(ax, 'Рисувай тук с мишката');
disableDefaultInteractivity(ax); ax.Toolbar.Visible = 'off';

axP = uiaxes(fig, 'Position', [340 200 140 140]);
hPrev = imagesc(axP, zeros(28));
colormap(axP, gray); clim(axP, [0 1]);
axis(axP, 'image'); axP.XTick = []; axP.YTick = [];
title(axP, 'Какво вижда моделът');
disableDefaultInteractivity(axP); axP.Toolbar.Visible = 'off';

lblResult = uilabel(fig, 'Position', [340 130 280 60], 'Text', '?', ...
    'FontSize', 40, 'FontWeight', 'bold');
lblConf = uilabel(fig, 'Position', [340 85 290 40], 'Text', '', 'WordWrap', 'on');
uilabel(fig, 'Position', [340 30 290 50], 'WordWrap', 'on', 'Text', ...
    sprintf('Модел: PCA (%d компонента) + KNN (k = %d)\nТочност на теста: %.1f%%', ...
    M.nComp, M.bestK, M.accPCA));

uibutton(fig, 'Text', 'Разпознай',     'Position', [20 30 95 35], ...
    'ButtonPushedFcn', @(~,~) onRecognize());
uibutton(fig, 'Text', 'Изчисти',       'Position', [122 30 95 35], ...
    'ButtonPushedFcn', @(~,~) clearCanvas());
uibutton(fig, 'Text', 'Зареди снимка', 'Position', [224 30 96 35], ...
    'ButtonPushedFcn', @(~,~) loadImage());

fig.WindowButtonDownFcn   = @(~,~) mouseDown();
fig.WindowButtonMotionFcn = @(~,~) mouseMove();
fig.WindowButtonUpFcn     = @(~,~) mouseUp();

%% Рисуване
    function p = currentPixel()
        cp = ax.CurrentPoint;            % позиция на мишката в платното
        p = round(cp(1, 1:2));           % p(1) = колона, p(2) = ред
        if any(p < 1) || any(p > S)
            p = [];                      % мишката е извън платното
        end
    end

    function mouseDown()
        p = currentPixel();
        if isempty(p), return; end
        drawing = true;
        lastPt = p;
        stamp(p);
        hImg.CData = canvas;
    end

    function mouseMove()
        if ~drawing, return; end
        p = currentPixel();
        if isempty(p), return; end
        % запълваме точките между предишната и сегашната позиция,
        % за да няма дупки в линията при бързо движение
        n = max(abs(p - lastPt)) + 1;
        xs = round(linspace(lastPt(1), p(1), n));
        ys = round(linspace(lastPt(2), p(2), n));
        for t = 1:n
            stamp([xs(t) ys(t)]);
        end
        lastPt = p;
        hImg.CData = canvas;
    end

    function mouseUp()
        drawing = false;
    end

    function stamp(p)
        % "отпечатва" кръглата четка около точка p
        r1 = max(p(2)-R, 1); r2 = min(p(2)+R, S);
        c1 = max(p(1)-R, 1); c2 = min(p(1)+R, S);
        b = brush((r1:r2) - p(2) + R + 1, (c1:c2) - p(1) + R + 1);
        canvas(r1:r2, c1:c2) = max(canvas(r1:r2, c1:c2), b);
    end

%% Разпознаване
    function onRecognize()
        recognizeDigit(canvas);              % взима текущото платно
    end

    function recognizeDigit(img)
        v = preprocessDigit(img);              % същата обработка като при обучението
        if ~any(v)
            lblResult.Text = '?';
            lblConf.Text = 'Няма нарисувано.';
            return;
        end
        hPrev.CData = reshape(v, 28, 28);
        vP = (v - M.mu) * M.coeffK;            % проектиране в PCA пространството
        [label, score] = predict(M.knnModel, vP);
        votes = round(max(score) * M.bestK);   % колко от съседите са "за"
        lblResult.Text = char(label);
        lblConf.Text = sprintf('%d от %d най-близки съседи гласуват за %s', ...
            votes, M.bestK, char(label));
    end

    function clearCanvas()
        canvas(:) = 0;
        hImg.CData = canvas;
        hPrev.CData = zeros(28);
        lblResult.Text = '?';
        lblConf.Text = '';
    end

    function loadImage()
        [f, pth] = uigetfile({'*.png;*.jpg;*.jpeg;*.bmp', 'Изображения'});
        if isequal(f, 0), return; end
        img = im2double(imread(fullfile(pth, f)));
        if size(img, 3) >= 3
            img = rgb2gray(img(:,:,1:3));
        end
        border = [img(1,:), img(end,:), img(:,1)', img(:,end)'];
        if mean(border) > 0.5
            img = 1 - img;                     % бял фон -> черен фон
        end
        canvas = min(max(imresize(img, [S S]), 0), 1);
        hImg.CData = canvas;
        recognizeDigit(canvas);
    end
end
