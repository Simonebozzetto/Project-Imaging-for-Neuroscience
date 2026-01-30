function [cleaned_fMRI_data,mean_fMRI] = mean_fMRI_signal(fMRI_data,individual_brain_mask,atlas,WM_mask,n_vol)
    % This function exclude voxels outside the individual mask and within 
    % the white matter mask and extract the mean fMRI signal for every 
    % parcel of the given atlas
    cleaned_fMRI_data = zeros(size(fMRI_data));
    parcels_idx = atlas(atlas ~= 0);
    parcels_num = unique(parcels_idx);
    mean_fMRI = zeros(length(parcels_num),n_vol);
    for jj = 1:n_vol
        tmp_fMRI = squeeze(fMRI_data(:,:,:,jj));
        valid_voxels_mask = (individual_brain_mask == 1) & (WM_mask == 0);
        tmp_fMRI = tmp_fMRI .* valid_voxels_mask;
        cleaned_fMRI_data(:,:,:,jj) = tmp_fMRI;
        for ii = 1:length(parcels_num)
            parc = parcels_num(ii); % with this I get the currently used parcel
            parc_voxel = atlas == parc; % now I get only the voxels of the Schaefer_segmentation which are from the current parcel
            mean_fMRI(ii,jj) = mean(tmp_fMRI(parc_voxel));
            clear parc_voxel
        end
        clear tmp_fMRI
    end



