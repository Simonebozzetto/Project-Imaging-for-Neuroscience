function LM = laplacian_matrix_function(A_Old)
    % expected as an imput a simmetric matrix
    A_Old = squeeze(A_Old);
    dim_matrix = size(A_Old,1);
    LM = zeros(dim_matrix);
    for ii = 1:dim_matrix
        k_ii = sum(A_Old(ii,:));
        for jj = 1:dim_matrix
            if ii == jj
                LM(ii,jj) = k_ii;
            elseif (ii ~= jj && A_Old(ii,jj) == 1)
                LM(ii,jj) = -1;
            else 
                LM(ii,jj) = 0;
            end
        end
    end
end

