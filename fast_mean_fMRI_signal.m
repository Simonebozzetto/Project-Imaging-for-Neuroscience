function [cleaned_fMRI_data, mean_fMRI] = fast_mean_fMRI_signal(fMRI_data, individual_brain_mask, atlas, WM_mask, n_vol)

    % Maschera dei voxel validi (dentro al cervello e fuori dalla sostanza bianca)
    valid_mask = (individual_brain_mask == 1) & (WM_mask == 0) & (atlas ~= 0);

    parcels_num = unique(atlas(valid_mask));
    n_parcels = length(parcels_num);

    mean_fMRI = zeros(n_parcels, n_vol);
    cleaned_fMRI_data = zeros(size(fMRI_data));

    % Applichiamo la maschera ai dati temporali
    for jj = 1:n_vol
        % Estrai volume al tempo jj
        tmp_vol = squeeze(fMRI_data(:, :, :, jj));

        % Applica la maschera valida
        tmp_vol(~valid_mask) = 0;
        cleaned_fMRI_data(:, :, :, jj) = tmp_vol;

        % Calcola media per ciascun parcel
        for ii = 1:n_parcels
            parc = parcels_num(ii);
            parc_mask = (atlas == parc) & valid_mask;
            mean_fMRI(ii, jj) = mean(tmp_vol(parc_mask));
        end
    end
end