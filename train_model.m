%% Курсова работа: Разпознаване на ръкописни цифри (0-9)
% Данни: MNIST (истински ръкописни цифри, 28x28 пиксела)
% Методи:
%   PCA - намаляване на размерността (784 пиксела -> няколко десетки признака)
%   KNN - класификация ("на кои познати цифри прилича най-много")
% Резултат: файл digit_model.mat, който се ползва от приложението DigitApp.m

clc; clear; close all;
rng(1);   % еднакви "случайни" числа при всяко пускане -> еднакви резултати

%% 1. Зареждане на данните: MNIST - 70 000 истински ръкописни цифри 28x28
% При първото пускане се свалят 4 файла (~11 MB) в папка mnist
mnistDir = 'mnist';
baseUrl = 'https://storage.googleapis.com/cvdf-datasets/mnist/';
files = {'train-images-idx3-ubyte', 'train-labels-idx1-ubyte', ...
         't10k-images-idx3-ubyte',  't10k-labels-idx1-ubyte'};
if ~isfolder(mnistDir), mkdir(mnistDir); end
for f = 1:numel(files)
    if ~isfile(fullfile(mnistDir, files{f}))
        fprintf('Сваляне на %s...\n', files{f});
        gz = websave(fullfile(mnistDir, [files{f} '.gz']), [baseUrl files{f} '.gz']);
        gunzip(gz, mnistDir);
        delete(gz);
    end
end

[imgsTrainAll, YTrainAll] = loadMNIST(fullfile(mnistDir, files{1}), fullfile(mnistDir, files{2}));
[imgsTestAll,  YTestAll]  = loadMNIST(fullfile(mnistDir, files{3}), fullfile(mnistDir, files{4}));
fprintf('MNIST: %d за обучение, %d за тест\n', numel(YTrainAll), numel(YTestAll));

%% 2. Подбор: 20 000 за обучение и 5 000 за тест (за да е бързо)
% Тестовите картинки са от отделния тестов файл на MNIST - писани от
% други хора, моделът не ги вижда при обучението -> честна оценка
nTrain = 20000; nTest = 5000;
iTr = randperm(numel(YTrainAll), nTrain);
iTe = randperm(numel(YTestAll),  nTest);
YTrain = YTrainAll(iTr);
YTest  = YTestAll(iTe);

%% 3. Предварителна обработка: всяка картинка -> ред от 784 числа
fprintf('Обработка на изображенията...\n');
XTrain = zeros(nTrain, 784);
for i = 1:nTrain
    XTrain(i,:) = preprocessDigit(imgsTrainAll(:,:,iTr(i)));
end
XTest = zeros(nTest, 784);
for i = 1:nTest
    XTest(i,:) = preprocessDigit(imgsTestAll(:,:,iTe(i)));
end
disp('Брой картинки по цифри (обучение):');
disp(countcats(YTrain)');

% Примери: оригинал (горе) и след обработка (долу)
figure('Name', 'Примери');
for d = 0:9
    i = find(YTrain == num2str(d), 1);
    subplot(2, 10, d+1);  imshow(imgsTrainAll(:,:,iTr(i)));   title(num2str(d));
    subplot(2, 10, d+11); imshow(reshape(XTrain(i,:), 28, 28));
end
sgtitle('Оригинал (горе) и след обработка (долу)');

%% 4. PCA - намаляване на размерността
[coeff, scoreTrain, ~, ~, explained, mu] = pca(XTrain);
cumExplained = cumsum(explained);
nComp = find(cumExplained >= 90, 1);   % колкото компонента пазят 90% от информацията
fprintf('PCA: %d компонента пазят %.1f%% от дисперсията (вместо 784 пиксела)\n', ...
    nComp, cumExplained(nComp));

coeffK  = coeff(:, 1:nComp);
XTrainP = scoreTrain(:, 1:nComp);
XTestP  = (XTest - mu) * coeffK;       % тестът се проектира със СЪЩИТЕ компоненти

figure('Name', 'PCA');
plot(cumExplained, 'LineWidth', 2); hold on;
xline(nComp, 'r--', sprintf('%d компонента', nComp));
yline(90, 'r--', '90%');
xlabel('Брой главни компоненти'); ylabel('Натрупана дисперсия (%)');
title('PCA - колко информация пазим'); grid on; xlim([0 200]);

%% 5. Избор на k за KNN (5-кратна кросвалидация върху обучаващите данни)
% k = 1 не се пробва: един-единствен съсед лесно подвежда, когато входът
% (рисунка с мишка) изглежда малко по-различно от обучаващите картинки
kValues = [3 5 7 9 15 25];
cvAcc = zeros(size(kValues));
for j = 1:numel(kValues)
    m = fitcknn(XTrainP, YTrain, 'NumNeighbors', kValues(j), 'KFold', 5);
    cvAcc(j) = (1 - kfoldLoss(m)) * 100;
    fprintf('k = %2d -> точност %.2f%%\n', kValues(j), cvAcc(j));
end
[~, best] = max(cvAcc);
bestK = kValues(best);
fprintf('Избрано k = %d\n', bestK);

figure('Name', 'Избор на k');
plot(kValues, cvAcc, 'o-', 'LineWidth', 2, 'MarkerSize', 8);
xlabel('k (брой съседи)'); ylabel('Точност (%)');
title('KNN - точност според броя съседи'); grid on;

%% 6. Финален модел и оценка върху теста
knnModel = fitcknn(XTrainP, YTrain, 'NumNeighbors', bestK);
tic; YPred = predict(knnModel, XTestP); timePCA = toc;
accPCA = mean(YPred == YTest) * 100;

% Сравнение: същият KNN, но директно върху 784-те пиксела (без PCA)
knnRaw = fitcknn(XTrain, YTrain, 'NumNeighbors', bestK);
tic; YPredRaw = predict(knnRaw, XTest); timeRaw = toc;
accRaw = mean(YPredRaw == YTest) * 100;

fprintf('\n=== Резултати върху теста ===\n');
fprintf('KNN без PCA (784 признака): точност %.2f%%, време %.2f s\n', accRaw, timeRaw);
fprintf('KNN с PCA   (%3d признака): точност %.2f%%, време %.2f s\n', nComp, accPCA, timePCA);

figure('Name', 'Матрица на объркванията');
confusionchart(YTest, YPred, 'RowSummary', 'row-normalized');
title(sprintf('PCA + KNN (k = %d), точност %.2f%%', bestK, accPCA));

% Примери за грешки
wrong = find(YPred ~= YTest);
if ~isempty(wrong)
    figure('Name', 'Грешки');
    for j = 1:min(10, numel(wrong))
        subplot(2, 5, j);
        imshow(reshape(XTest(wrong(j),:), 28, 28));
        title(sprintf('вярно %s, каза %s', char(YTest(wrong(j))), char(YPred(wrong(j)))));
    end
    sgtitle('Цифри, които моделът сбърка');
end

%% 7. Запазване на модела за приложението
save('digit_model.mat', 'knnModel', 'coeffK', 'mu', 'nComp', 'bestK', 'accPCA');
fprintf('\nМоделът е запазен в digit_model.mat. Стартирай DigitApp.\n');
