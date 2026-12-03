function types = prepare_node_ecology_types(fields, net, profile)
%PREPARE_NODE_ECOLOGY_TYPES Validate and index the selected MAT annotation block.

    if isempty(profile.mat_fields)
        types = struct();
        return;
    end
    if ~isstruct(fields) || ~all(isfield(fields, profile.mat_fields)) || ...
            ~isequal(fields.node_ecology_types_schema, 'gateway_node_ecology_types_v1')
        error('WLNMDirNegNodeEcology:TypesSchema', ...
            'The %s variant requires MATs from build_wlnm_node_ecology_type_mats.py.', ...
            profile.mode);
    end

    n = size(net, 1);
    if strcmp(profile.mode, 'metabolic_types')
        channels = fields.metabolic_type_one_hot;
        if ~isa(channels, 'uint8') || ~isequal(size(channels), [n, 10]) || ...
                any(channels(:) > 1) || any(sum(channels, 2) ~= 1)
            error('WLNMDirNegNodeEcology:MetabolicTypes', ...
                'Metabolic annotations must be an N-by-10 uint8 one-hot matrix.');
        end
        types = struct('metabolic', channels);
        return;
    end

    pairs = fields.interaction_type_pairs;
    channels = fields.interaction_type_multi_hot;
    if ~isa(pairs, 'int32') || ~ismatrix(pairs) || size(pairs, 2) ~= 2 || ...
            any(pairs(:) < 1 | pairs(:) > n) || any(pairs(:, 1) == pairs(:, 2)) || ...
            ~isa(channels, 'uint8') || ~isequal(size(channels), [size(pairs, 1), 8]) || ...
            any(channels(:) > 1) || any(sum(channels, 2) == 0) || ...
            any(channels(:, 8) & any(channels(:, 1:7), 2))
        error('WLNMDirNegNodeEcology:InteractionTypes', ...
            'Interaction annotations require one-based directed pairs and eight uint8 channels per pair.');
    end

    pairs = double(pairs);
    edge_ids = sparse(pairs(:, 1), pairs(:, 2), (1:size(pairs, 1))', n, n);
    adjacency = spones(sparse(net));
    adjacency = adjacency - spdiags(diag(adjacency), 0, n, n);
    if nnz(edge_ids) ~= size(pairs, 1) || ~isequal(spones(edge_ids), adjacency)
        error('WLNMDirNegNodeEcology:InteractionAlignment', ...
            'Interaction pairs must match the directed off-diagonal adjacency exactly once.');
    end
    types = struct('edge_ids', edge_ids, 'channels', channels);
end
