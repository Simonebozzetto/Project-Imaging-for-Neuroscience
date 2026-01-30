close all
clear all
clc
%% Paths necessary to load all the data
base_path='C:\Università\Magistrale\1_Primo_Anno\2_Imaging_for_Neuroscience\HOMEWORK\Dati'; 
old_path = fullfile('C:\Università\Magistrale\1_Primo_Anno\2_Imaging_for_Neuroscience\HOMEWORK\Dati\old');
young_path = fullfile('C:\Università\Magistrale\1_Primo_Anno\2_Imaging_for_Neuroscience\HOMEWORK\Dati\young');
%%
%%%%%%%%%%%%%%%%% LOAD DATASET %%%%%%%%%%%%%%%%%%
%% Symmetric atlas MNI152 - 100 parcels
Schaefer_segmentation = load_untouch_nii('Schaefer_segmentation.nii.gz');
Schaefer_segmentation = double(Schaefer_segmentation.img);
% implay(Schaefer_segmentation)
n_parcels = unique(Schaefer_segmentation(Schaefer_segmentation ~= 0));

load labels.mat;
labels = string(cellstr(labels));
labels = replace(labels, {'{','}'}, ''); 
labels = replace(labels, {'_'}, ' '); 
labels = labels';
%% White matter mask of the MNI152 symmetric atlas
WM_mask = load_untouch_nii('MNI_WM_mask.nii.gz');
WM_mask = double(WM_mask.img);
% implay(WM_mask)
% as a mask it should has only 0 and 1 values
% unique(WM_mask)
%% load other data
TR = 1;
window_length = 20;
sliding_step = 2*TR;
n_vol = 400;
%% Old subjects
old_subj = dir(fullfile(old_path,'sub*'));
N_old_subjs=length(old_subj);

for subj = 1:N_old_subjs
    individual_brain_mask_old = load_untouch_nii(fullfile(old_subj(subj).folder,old_subj(subj).name,'brain_mask.nii.gz'));
    individual_brain_mask_old = double(individual_brain_mask_old.img);
    
    fMRI_data_old = load_untouch_nii(fullfile(old_subj(subj).folder,old_subj(subj).name,'preproc_rs_fMRI.nii.gz'));
    fMRI_data_old = double(fMRI_data_old.img);

    [cleaned_fMRI_data_old,mean_fMRI_old] = mean_fMRI_signal(fMRI_data_old,individual_brain_mask_old,Schaefer_segmentation,WM_mask,n_vol);
    mean_fMRI_old = mean_fMRI_old'; 

    % 2)
    [SFC_old, p_old] = corr(mean_fMRI_old);
    zFC_old = atanh(SFC_old);

    figure(1)
    subplot(2,5,subj)
    imagesc(zFC_old)
    axis square
    colorbar
    caxis([-1 1])
    colormap jet
%     set(gca,'XTick',1:n_parcels(end),'XTickLabel',labels,'XTickLabelRotation',90,'FontSize',5.5)
%     set(gca,'YTick',1:n_parcels(end),'YTickLabel',labels,'FontSize',5.5)
    %   set(gcf, 'Position', get(0, 'Screensize'));
    title(['Static FC- ',old_subj(subj).name],'FontSize',12)

    % 3)
    [upper_dFC_old, upper_idx] = upper_dFC_function(mean_fMRI_old,window_length,TR,sliding_step);
    % 4)
    upper_FC_old_all(subj,:,:) = upper_dFC_old;
end
%%
% 5) Characterization of the old population: 
%   a. Pack in a matrix all the upper triangular part from each of the 
%      computed FC matrices of all the old HC. 
%      In order to identify the states, perform a clustering analysis: 
%      test from 2 to 10 number of clusters, and using the silhouette 
%      approach identify the optimal number of clusters (named K_Old). 
%      (NB: the silhouette approach often returns 2 as the optimal number 
%      of clusters, thus when choosing, it would be reasonable to consider 
%      the local maxima). 
n_dyn_wind = size(upper_FC_old_all,2);
n_triu = length(upper_idx);
%                         % dato che mancano dati devo unire alla matrice un altra riga
%                         upper_FC_old_all(10,:,:) = zeros(191,4950);
% Creo un vettore che ripete ogni soggetto per n_win volte
subject_ids = repelem(1:N_old_subjs, n_dyn_wind)';  % vettore che identifica le finestre di un soggetto
upper_FC_old_all_2D = reshape(upper_FC_old_all,N_old_subjs*n_dyn_wind,n_triu);
% set seed (for reproducibility)
seed=42;
rng(seed)
mean_silhouette = zeros(10,1);
for k = 2:10
    [idx,~] = kmeans(upper_FC_old_all_2D, k, 'Replicates' , 10);
    s = silhouette(upper_FC_old_all_2D,idx,'Euclidean');
    mean_silhouette(k) = mean(s);
    figure(2)
    plot(k,mean_silhouette(k),'o','LineWidth',3)
    hold on
    clear idx
    clear s
end
clear k
K_optimal = find(mean_silhouette == max(mean_silhouette));
if K_optimal == 2
    avoid_k = 3:10;
    K_optimal_2 = find(mean_silhouette == max(mean_silhouette(avoid_k)));
end
[clust_K_optimal,centroids_K_optimal] = kmeans(upper_FC_old_all_2D,K_optimal,'Replicates',10);
[clust_K_optimal_2,centroids_K_optimal_2] = kmeans(upper_FC_old_all_2D,K_optimal_2,'Replicates',10);
figure(3)
subplot(121)
silhouette(upper_FC_old_all_2D,clust_K_optimal,'Euclidean')
subplot(122)
silhouette(upper_FC_old_all_2D,clust_K_optimal_2,'Euclidean')
% now is the moment to choose the best K_Old
K_Old = K_optimal_2;
[clust_K_Old,centroids_K_Old] = kmeans(upper_FC_old_all_2D,K_Old,'Replicates',10);
clear K_optimal
clear K_optimal_2
clear centroids_K_optimal
clear centroids_K_optimal_2
clear clust_K_optimal
clear clust_K_optimal_2

%   b. Compute the fractional occupancy for each old HC (i.e. the time 
%      spent by a subject in each state defined as the number of windows 
%      assigned to one mode divided through the total number of generated 
%      windows) 
fractional_occupancy = zeros(N_old_subjs,K_Old);
for ii = 1:N_old_subjs
    tmp_subj_clust = clust_K_Old(subject_ids == ii);
    for jj = 1:K_Old
        fractional_occupancy(ii,jj) = sum(tmp_subj_clust == jj)/n_dyn_wind;
    end
end
clear ii jj
clear tmp_subj_clust

%   c. For each state, by considering the centroid of the state 
%      (i.e the centroids of each K_Old cluster):
%           i. 
%           reduce the density of the matrix by setting to 1 the top 20% 
%           highest positive values otherwise set to 0 the remaining values. 
%           Call this matrix A_Old (you’ll have one A_Old for each 
%           centroid, thus you can use A_Old_1, A_Old_2, ….)
dim_matrix = 100;
A_Old_all = zeros(N_old_subjs,dim_matrix,dim_matrix);
for cc = 1:K_Old
    A_Old = zeros(dim_matrix);
    centroid = centroids_K_Old(cc,:);
    % i have to get the index of the upper triangular part of the matrix
    idx_triangular_matrix = find(triu(ones(dim_matrix), 1));  
    % I can assign the values of the centroid to the matrix
    A_Old(idx_triangular_matrix) = centroid;
    % the matrix should be simmetric
    A_Old = A_Old + A_Old';
    % put to 0 negative values
    A_Old(A_Old<0) = 0;
    % find the highest 20% values
    tmp = A_Old(:);
    tmp = sort(tmp, 'descend');
    n_top_val = round(0.2 * length(tmp));
    min_top_val = tmp(n_top_val);
    % set 1 to the 20% highest values
    A_Old = double(A_Old > min_top_val);
    A_Old_all(cc,:,:) = A_Old;
    clear centroid
    clear A_Old
    clear tmp
    clear n_top_val
    clear min_top_val
    clear idx_triangular_matrix
end
clear cc

%         ii. 
%         For each A_Old calculate the Laplacian matrix: 
laplacian_A_Old_all = zeros(size(A_Old_all));
for cc = 1:K_Old
    laplacian_A_Old_all(cc,:,:) = laplacian_matrix_function(A_Old_all(cc,:,:));
end
clear cc

%           iii.
%           For each Laplacian matrix, calculate the principal eigenvector,
%           i.e. the eigenvector corresponding to the eigenvalue of lowest 
%           magnitude (0 eigenvalues excluded). 
%           Named it Gradient_Old (you ll have one Gradient for each 
%           Laplacian matrix, thus you can use Gradient_Old_1, 
%           Gradient_Old_2,… or you can pack all the Gradient_Olds in a 
%           matrix) 
Gradient_Olds = zeros(K_Old,dim_matrix);
for ii = 1:K_Old
    [eigenvectors,eigenvalues] = eig(squeeze(laplacian_A_Old_all(ii,:,:)));

    eigenvalues = diag(eigenvalues);

    non_zero_idx = find(abs(eigenvalues) > 1e-10); 
    non_zero_eigenvalues = abs(eigenvalues(non_zero_idx));

    [~,idx_min] = min(non_zero_eigenvalues);
    idx_min = non_zero_idx(idx_min);

    Gradient_Olds(ii,:) = (eigenvectors(:,idx_min));

    clear eigenvectors
    clear eigenvalues
    clear non_zero_idx
    clear non_zero_eigenvalues
    clear idx_min
end
clear ii
%% Young 
young_subj = dir(fullfile(young_path,'sub*'));
N_young_subjs=length(young_subj);

for subj = 1:N_young_subjs
    % 1)
    individual_brain_mask_young = load_untouch_nii(fullfile(young_subj(subj).folder,young_subj(subj).name,'brain_mask.nii.gz'));
    individual_brain_mask_young = double(individual_brain_mask_young.img);
    
    fMRI_data_young = load_untouch_nii(fullfile(young_subj(subj).folder,young_subj(subj).name,'preproc_rs_fMRI.nii.gz'));
    fMRI_data_young = double(fMRI_data_young.img);

    [cleaned_fMRI_data_young,mean_fMRI_young] = mean_fMRI_signal(fMRI_data_young,individual_brain_mask_young,Schaefer_segmentation,WM_mask,n_vol);
    mean_fMRI_young = mean_fMRI_young'; 

    % 2)
    [SFC_young, p_young] = corr(mean_fMRI_young);
    zFC_young = atanh(SFC_young);

    figure(4)
    subplot(2,5,subj)
    imagesc(zFC_young)
    axis square
    colorbar
    caxis([-1 1])
    colormap jet
%     set(gca,'XTick',1:n_parcels(end),'XTickLabel',labels,'XTickLabelRotation',90,'FontSize',5.5)
%     set(gca,'YTick',1:n_parcels(end),'YTickLabel',labels,'FontSize',5.5)
%     set(gcf, 'Position', get(0, 'Screensize'));
    title(['Static FC- ',young_subj(subj).name],'FontSize',12)
    
    % 3)
    [upper_dFC_young, upper_idx_young] = upper_dFC_function(mean_fMRI_young,window_length,TR,sliding_step);
    % 4)
    upper_FC_young_all(subj,:,:) = upper_dFC_young;
end
%%
% 6)
%   a.
n_dyn_wind_young = size(upper_FC_young_all,2);
n_triu_young = length(upper_idx_young);
                        % dato che mancano dati devo unire alla matrice un altra riga
                        upper_FC_young_all(10,:,:) = zeros(191,4950);
% Creo un vettore che ripete ogni soggetto per n_win volte
subject_young_ids = repelem(1:N_young_subjs, n_dyn_wind_young)';  % vettore che identifica le finestre di un soggetto
upper_FC_young_all_2D = reshape(upper_FC_young_all,N_young_subjs*n_dyn_wind_young,n_triu_young);
% set seed (for reproducibility)
seed=42;
rng(seed)
mean_silhouette_young = zeros(10,1);
for k = 2:10
    [idx,~] = kmeans(upper_FC_young_all_2D, k, 'Replicates' , 10);
    s = silhouette(upper_FC_young_all_2D,idx,'Euclidean');
    mean_silhouette_young(k) = mean(s);
    figure(5)
    plot(k,mean_silhouette_young(k),'o','LineWidth',3)
    hold on
    clear idx
    clear s
end
clear k
K_optimal = find(mean_silhouette_young == max(mean_silhouette_young));
if K_optimal == 2
    avoid_k = 3:10;
    K_optimal_2 = find(mean_silhouette_young == max(mean_silhouette_young(avoid_k)));
end
[clust_K_optimal_young,centroids_K_optimal_young] = kmeans(upper_FC_young_all_2D,K_optimal,'Replicates',10);
[clust_K_optimal_young_2,centroids_K_optimal_young_2] = kmeans(upper_FC_young_all_2D,K_optimal_2,'Replicates',10);
figure(6)
subplot(121)
silhouette(upper_FC_young_all_2D,clust_K_optimal_young,'Euclidean')
subplot(122)
silhouette(upper_FC_young_all_2D,clust_K_optimal_young_2,'Euclidean')
% now is the moment to choose the best K_Old
K_Young = K_optimal_2;
[clust_K_Young,centroids_K_Young] = kmeans(upper_FC_young_all_2D,K_Young,'Replicates',10);
clear K_optimal
clear K_optimal_2
clear centroids_K_optimal_young
clear centroids_K_optimal_young_2
clear clust_K_optimal_young
clear clust_K_optimal_young_2

%   b.
fractional_occupancy_young = zeros(N_young_subjs,K_Young);
for ii = 1:N_young_subjs
    tmp_subj_clust = clust_K_Young(subject_young_ids == ii);
    for jj = 1:K_Young
        fractional_occupancy_young(ii,jj) = sum(tmp_subj_clust == jj)/n_dyn_wind_young;
    end
end
clear ii jj
clear tmp_subj_clust

%   c. 
%           i. 
dim_matrix_young = 100;
A_Young_all = zeros(N_young_subjs,dim_matrix_young,dim_matrix_young);
for cc = 1:K_Young
    A_Young = zeros(dim_matrix);
    centroid = centroids_K_Young(cc,:);
    idx_triangular_matrix = find(triu(ones(dim_matrix_young), 1));  
    A_Young(idx_triangular_matrix) = centroid;
    % the matrix should be simmetric
    A_Young = A_Young + A_Young';
    % put to 0 negative values
    A_Young(A_Young<0) = 0;
    % find the highest 20% values
    tmp = A_Young(:);
    tmp = sort(tmp, 'descend');
    n_top_val = round(0.2 * length(tmp));
    min_top_val = tmp(n_top_val);
    % set 1 to the 20% highest values
    A_Young = double(A_Young > min_top_val);
    A_Young_all(cc,:,:) = A_Young;
    clear centroid
    clear A_Young
    clear tmp
    clear n_top_val
    clear min_top_val
    clear idx_triangular_matrix
end
clear cc
%         ii. 
laplacian_A_Young_all = zeros(size(A_Young_all));
for cc = 1:K_Young
    laplacian_A_Young_all(cc,:,:) = laplacian_matrix_function(A_Young_all(cc,:,:));
end
clear cc
%         iii.
Gradient_Youngs = zeros(K_Old,dim_matrix_young);
for ii = 1:K_Young
    [eigenvectors,eigenvalues] = eig(squeeze(laplacian_A_Young_all(ii,:,:)));

    eigenvalues = diag(eigenvalues);

    non_zero_idx = find(abs(eigenvalues) > 1e-10); 
    non_zero_eigenvalues = abs(eigenvalues(non_zero_idx));

    [~,idx_min] = min(non_zero_eigenvalues);
    idx_min = non_zero_idx(idx_min);

    Gradient_Youngs(ii,:) = (eigenvectors(:,idx_min));

    clear eigenvectors
    clear eigenvalues
    clear non_zero_idx
    clear non_zero_eigenvalues
    clear idx_min
end
clear ii
%% just a little space to save some data!
save('young_data.mat', 'A_Young_all', 'centroids_K_Young', 'clust_K_Young', 'K_Young', 'fractional_occupancy_young', 'Gradient_Youngs', 'laplacian_A_Young_all', 'mean_silhouette_young', 'SFC_young', 'upper_FC_young_all', 'upper_FC_young_all_2D');
save('old_data.mat', 'A_Old_all', 'centroids_K_Old', 'clust_K_Old', 'K_Old', 'fractional_occupancy', 'Gradient_Olds', 'laplacian_A_Old_all', 'mean_silhouette', 'SFC_old', 'upper_FC_old_all', 'upper_FC_old_all_2D');

%% 7) Comparison between young and old: 
%   i. Is K_Old equal to K_Young? 
if K_Old == K_Young
    fprintf('The number of clusters for both young and old HC are equal: K = %d\n', K_Old)
else
    fprintf('The number of clusters for both young and old HC are different: \n')
    fprintf('K_Old = %d\n', K_Old)
    fprintf('K_Young = %d\n', K_Young)
end
%   ii. Generate a matrix:  
%       [named Corr_All, expected size (K_old+K_Young)x (K_old+K_Young) ] 
%       by performing the Pearson correlation between all the Gradient's 
%       (both Old and Young) 
Gradient_All = [Gradient_Olds; Gradient_Youngs];
Corr_All = corr(Gradient_All');
figure(7)
imagesc(Corr_All)           % crea la heatmap
colorbar            % aggiunge la barra dei colori
colormap('jet')             % scegli una mappa colori (puoi usare anche 'hot', 'parula', ecc.)
axis square                 % per mantenere l'aspetto quadrato
title('Correlation Matrix: Gradient Old vs Gradient Young')
xlabel('States')
ylabel('States')
hold on;
xline(K_Old+0.5, '--k');
yline(K_Old+0.5, '--k');
%   iii. Which is the senior control state that least resemble the youth 
%        states? Provide a metric to quantify this decision.

% So, we have to find the state between youngs and olds which is the least
% correlated based on their gradients
% first of all, we take only the correlations between the olds and the
% youngs
Corr_Y_O = Corr_All(1:K_Old,K_Old+1:end);
% then we calculate the mean for the correlations
mean_corr_with_Old = mean(Corr_Y_O,2);
% and we take the minimum of the mean to identify the least state
[value_least_similar_mean, least_similar_state] = min(mean_corr_with_Old);

% or we could also calculate the maximum correlation among young and old
% states and take the mimimum of them
max_corr_with_old = max(Corr_Y_O, [], 2);
[~, idx_least_similar] = min(max_corr_with_old);
% in particoular we got the same results with the two methods!