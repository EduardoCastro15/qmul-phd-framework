function profile = node_ecology_profile(version)
%NODE_ECOLOGY_PROFILE Input and logging protocol for each holdout variant.

    profile = struct('mode', 'baseline', 'node_dim', 70, 'input_dim', 160, ...
        'mat_fields', {{}}, ...
        'masking_protocol', 'binary_and_weighted_candidate_mask_v1');
    switch lower(strtrim(char(string(version))))
        case 'wlnm_dir_neg_node_ecology'
            return;
        case 'wlnm_dir_neg_node_ecology_interaction_types'
            profile.mode = 'interaction_types';
            profile.input_dim = 880;
            profile.mat_fields = {'node_ecology_types_schema', ...
                'interaction_type_pairs', 'interaction_type_multi_hot'};
            profile.masking_protocol = 'binary_weighted_and_interaction_candidate_mask_v1';
        case 'wlnm_dir_neg_node_ecology_metabolic_types'
            profile.mode = 'metabolic_types';
            profile.node_dim = 170;
            profile.input_dim = 260;
            profile.mat_fields = {'node_ecology_types_schema', 'metabolic_type_one_hot'};
        otherwise
            profile = [];
    end
end
