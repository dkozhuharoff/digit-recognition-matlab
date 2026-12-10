function [imgs, labels] = loadMNIST(imgFile, lblFile)
% LOADMNIST  Чете MNIST файловете (формат IDX).
%   imgs   - 28x28xN масив (uint8)
%   labels - N x 1 categorical с цифрите '0'..'9'

% Картинки: 4 числа заглавие (magic, брой, редове, колони), после пикселите
fid = fopen(imgFile, 'r', 'b');          % 'b' = big-endian
fread(fid, 1, 'int32');                  % magic number (не ни трябва)
n    = fread(fid, 1, 'int32');
rows = fread(fid, 1, 'int32');
cols = fread(fid, 1, 'int32');
data = fread(fid, n*rows*cols, 'uint8=>uint8');
fclose(fid);
% пикселите са записани ред по ред -> reshape + обръщане на осите
imgs = permute(reshape(data, cols, rows, n), [2 1 3]);

% Етикети: 2 числа заглавие, после по 1 байт на картинка
fid = fopen(lblFile, 'r', 'b');
fread(fid, 2, 'int32');
lbl = fread(fid, n, 'uint8');
fclose(fid);
labels = categorical(lbl, 0:9, string(0:9));
end
