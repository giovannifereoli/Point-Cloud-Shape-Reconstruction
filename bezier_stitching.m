%% Initialization
clear; clc; close;

% Save as MAT
generate_pc_measurement('Eros.obj', 'Eros_pc.mat', 0.0001, 0.5); 

%% Create Clusters

% Cluster
num_clusters = 50;         % Number of clusters for K-Means
extract_kmeans_cluster('Eros_pc.mat', num_clusters);

%% Fit and stich

% Get field names (i.e., cluster names)
cluster_names = fieldnames(cluster_data);
num_clusters = numel(cluster_names);

% Store transformed clusters, translations, rotations, and Bézier surfaces
transformed_clusters = cell(num_clusters, 1);
translations = cell(num_clusters, 1);
rotations = cell(num_clusters, 1);
bezier_surfaces_LLS = cell(num_clusters, 1);
bezier_surfaces_NLLS = cell(num_clusters, 1);

colors = lines(num_clusters); % Unique color for each cluster

% Iterate through each cluster
for i = 1:num_clusters
    cluster_name = cluster_names{i};
    x = cluster_data.(cluster_name);
    
    % Step 1: Compute centroid and center the point cloud
    centroid = mean(x, 1);
    x_centered = x - centroid;

    % Step 2: Perform PCA to determine best-fitting plane
    [coeff, ~, latent] = pca(x_centered);
    normal = coeff(:,3); % The normal to the best-fitting plane

    % Step 3: Rotate to align normal with Z-axis
    z_target = [0; 0; 1]; % Desired normal direction
    rotation_axis = cross(normal, z_target);
    rotation_angle = acos(dot(normal, z_target) / (norm(normal) * norm(z_target)));

    % Construct the rotation matrix using Rodrigues' formula
    if norm(rotation_axis) > 1e-6
        rotation_axis = rotation_axis / norm(rotation_axis); % Normalize axis
        K = [0 -rotation_axis(3) rotation_axis(2);
             rotation_axis(3) 0 -rotation_axis(1);
             -rotation_axis(2) rotation_axis(1) 0]; % Skew-symmetric matrix

        R = eye(3) + sin(rotation_angle) * K + (1 - cos(rotation_angle)) * (K * K);
        x_aligned = (R * x_centered')'; % Apply rotation
    else
        R = eye(3); % No rotation needed
        x_aligned = x_centered;
    end

    % Store transformed cluster and transformations
    transformed_clusters{i} = x_aligned;
    translations{i} = centroid;
    rotations{i} = R;

    % Bézier Surface Fitting

    % Determine fitting parameters
    n = 3;                     % Bézier surface order
    p = round(sqrt(size(x_aligned,1))); % Estimate grid size based on point count
    q = 200;                   % Number of evaluation points

    % Generate normalized knot grid
    [u, v] = meshgrid(linspace(0,1,q)); % Evaluation grid

    % % Normalize u and v based strictly on the given point cloud x
    % u_data = (x(:,1) - min(x(:,1))) / (max(x(:,1)) - min(x(:,1)));
    % v_data = (x(:,2) - min(x(:,2))) / (max(x(:,2)) - min(x(:,2)));
    % 
    % % Clamp u and v to the range of the original data to prevent extrapolation
    % u = max(min(u, max(u_data)), min(u_data));
    % v = max(min(v, max(v_data)), min(v_data));
    % 
    % K = convhull(u_data, v_data); % Get convex hull indices
    % in_hull = inhull([u(:), v(:)], [u_data, v_data]); % Check if inside convex hull
    % 
    % % Mask out points outside the convex hull
    % u(~in_hull) = NaN;
    % v(~in_hull) = NaN;

    % Least Squares Bézier Fit (LLS)
    tic
    [i_fit, r1] = bsfit(x_aligned, n);  
    bezier_surfaces_LLS{i} = i_fit; % Store LLS fit
    toc

    % Non-Linear Least Squares Bézier Fit (NLLS)
    tic
    [j_fit, r2] = bsfit(x_aligned, n, [], [], 'plot', 1);
    bezier_surfaces_NLLS{i} = j_fit; % Store NLLS fit
    toc

    % Evaluate Bézier surfaces
    [a, b, c] = bsval(i_fit, u, v); % LLS
    [d, e, f] = bsval(j_fit, u, v); % NLLS

    % Transform Bézier surfaces back to original reference frame
    surface_LLS = (R' * [a(:), b(:), c(:)]')' + centroid;
    surface_NLLS = (R' * [d(:), e(:), f(:)]')' + centroid;

    % Reshape back into grid form
    a = reshape(surface_LLS(:,1), size(a));
    b = reshape(surface_LLS(:,2), size(b));
    c = reshape(surface_LLS(:,3), size(c));

    d = reshape(surface_NLLS(:,1), size(d));
    e = reshape(surface_NLLS(:,2), size(e));
    f = reshape(surface_NLLS(:,3), size(f));

    % Plot LLS Bézier Surface
    figure(4);
    hold on;
    surf(a, b, c, 'EdgeColor', 'none', 'FaceAlpha', 0.8, 'FaceColor', colors(i, :));
    title('LLS Bézier Surface Fitting', 'Interpreter', 'latex', 'FontSize', 14);
    xlabel('$X$', 'Interpreter', 'latex', 'FontSize', 12);
    ylabel('$Y$', 'Interpreter', 'latex', 'FontSize', 12);
    zlabel('$Z$', 'Interpreter', 'latex', 'FontSize', 12);
    axis equal;
    view(3);
    grid on;
    
    % Plot NLLS Bézier Surface
    figure(5);
    hold on;
    surf(d, e, f, 'EdgeColor', 'none', 'FaceAlpha', 0.8, 'FaceColor', colors(i, :));
    title('NLLS Bézier Surface Fitting', 'Interpreter', 'latex', 'FontSize', 14);
    xlabel('$X$', 'Interpreter', 'latex', 'FontSize', 12);
    ylabel('$Y$', 'Interpreter', 'latex', 'FontSize', 12);
    zlabel('$Z$', 'Interpreter', 'latex', 'FontSize', 12);
    axis equal;
    view(3);
    grid on;
end

% Save transformations & Bézier surfaces to workspace
assignin('base', 'transformed_clusters', transformed_clusters);
assignin('base', 'translations', translations);
assignin('base', 'rotations', rotations);
assignin('base', 'bezier_surfaces_LLS', bezier_surfaces_LLS);
assignin('base', 'bezier_surfaces_NLLS', bezier_surfaces_NLLS);

%% Helper Function

function in = inhull(testpts, xyz)
% Create a Delaunay triangulation for the original points
DT = delaunayTriangulation(xyz);

% Use `pointLocation` to determine if points are inside the triangulation
in = ~isnan(DT.pointLocation(testpts));
end

function generate_pc_measurement(obj_filename, output_filename, noise_level, downsample_ratio)
    % Reads a .obj file, extracts vertex coordinates, applies noise and downsampling, 
    % and saves as an nx3 point cloud.
    %
    % Inputs:
    %   obj_filename     - Path to the .obj file
    %   output_filename  - Path to save the nx3 point cloud matrix (.txt or .mat)
    %   noise_level      - Standard deviation of Gaussian noise (e.g., 0.001)
    %   downsample_ratio - Fraction of points to retain (0 < downsample_ratio <= 1)
    %
    % Example Usage:
    %   save_obj_as_pointcloud('model.obj', 'pointcloud.mat', 0.001, 0.5);

    % Open and read the .obj file
    fid = fopen(obj_filename, 'r');
    if fid == -1
        error('Cannot open file: %s', obj_filename);
    end
    
    % Initialize vertex list
    vertices = [];

    % Read file line by line
    while ~feof(fid)
        line = fgetl(fid);
        if startsWith(line, 'v ') % Only extract vertex lines
            data = sscanf(line(3:end), '%f %f %f'); % Read x, y, z
            vertices = [vertices; data']; % Append to vertex list
        end
    end
    
    % Close the file
    fclose(fid);

    % Add Gaussian Noise to the Point Cloud
    vertices_noisy = vertices + noise_level * randn(size(vertices));

    % Downsample Point Cloud Randomly
    num_points = size(vertices_noisy, 1);
    num_sample = round(downsample_ratio * num_points);
    idx_rand = randperm(num_points, num_sample); % Randomly select indices
    vertices_downsampled = vertices_noisy(idx_rand, :);

    % Plot the entire point cloud
    figure;
    scatter3(vertices_downsampled(:,1), vertices_downsampled(:,2), vertices_downsampled(:,3), 5, 'k.');
    title('Processed Point Cloud', 'Interpreter', 'latex', 'FontSize', 14);
    xlabel('$X$', 'Interpreter', 'latex', 'FontSize', 12);
    ylabel('$Y$', 'Interpreter', 'latex', 'FontSize', 12);
    zlabel('$Z$', 'Interpreter', 'latex', 'FontSize', 12);
    grid on; axis equal; view(3);

    % Save the processed point cloud
    if endsWith(output_filename, '.txt')
        writematrix(vertices_downsampled, output_filename, 'Delimiter', ' ');
    elseif endsWith(output_filename, '.mat')
        save(output_filename, 'vertices_downsampled');
    else
        error('Unsupported output format. Use .txt or .mat.');
    end
    
    fprintf('Processed point cloud saved to %s (%d points)\n', output_filename, size(vertices_downsampled, 1));
end

function extract_fcm_cluster(mat_filename, num_clusters)
    % Load the MAT file and detect point cloud variable
    data = load(mat_filename);
    varNames = fieldnames(data);

    % Find the 3D point cloud variable
    cut_pc = [];
    for i = 1:length(varNames)
        if ismatrix(data.(varNames{i})) && size(data.(varNames{i}),2) == 3
            cut_pc = data.(varNames{i});
            break;
        end
    end

    % Error if no valid point cloud is found
    if isempty(cut_pc)
        error('No valid point cloud found in %s. Check the variable names.', mat_filename);
    end

    % Apply Fuzzy C-Means clustering
    [center, U] = fcm(cut_pc, fcmOptions(NumClusters=num_clusters, ...
        Exponent=2));

    % Assign clusters based on highest membership values
    [~, idx] = max(U, [], 1);
    
    % Identify unique clusters
    unique_clusters = unique(idx);

    % Store each cluster separately in the workspace
    cluster_data = struct(); % Create a struct to hold cluster data
    for i = 1:num_clusters
        cluster_data.(sprintf('Cluster_%d', i)) = cut_pc(idx == i, :);
    end

    % Assign clusters to the workspace
    assignin('base', 'cluster_data', cluster_data);
    disp('Clusters stored in workspace as struct "cluster_data". Access each cluster as cluster_data.Cluster_X');

    % Visualization: Plot all clusters with mean points
    figure;
    hold on;
    grid on;
    box on;
    colors = lines(num_clusters); % Use distinct colors for each cluster

    % Scatter plot of all clusters
    for i = 1:num_clusters
        cluster_points = cut_pc(idx == i, :);
        scatter3(cluster_points(:,1), cluster_points(:,2), cluster_points(:,3), 10, colors(i,:), 'filled');
    end

    % Plot centroids with larger markers
    scatter3(center(:,1), center(:,2), center(:,3), 100, 'k', 'filled', 'd'); % Centroids in black diamonds

    % Labels and formatting
    title('Point Cloud Clustering with Fuzzy C-Means', 'Interpreter', 'latex', 'FontSize', 14);
    xlabel('$X$', 'Interpreter', 'latex', 'FontSize', 12);
    ylabel('$Y$', 'Interpreter', 'latex', 'FontSize', 12);
    zlabel('$Z$', 'Interpreter', 'latex', 'FontSize', 12);
    axis equal;
    legend(arrayfun(@(x) sprintf('Cluster %d', x), 1:num_clusters, 'UniformOutput', false), 'Location', 'best');
    hold off; grid on; view(3);
end

function extract_kmeans_cluster(mat_filename, num_clusters)
    % Load the MAT file and detect point cloud variable
    data = load(mat_filename);
    varNames = fieldnames(data);

    % Find the 3D point cloud variable
    cut_pc = [];
    for i = 1:length(varNames)
        if ismatrix(data.(varNames{i})) && size(data.(varNames{i}),2) == 3
            cut_pc = data.(varNames{i});
            break;
        end
    end

    % Error if no valid point cloud is found
    if isempty(cut_pc)
        error('No valid point cloud found in %s. Check the variable names.', mat_filename);
    end

    % Apply K-Means clustering
    [idx, C] = kmeans(cut_pc, num_clusters, 'Replicates', 5);

    % Identify unique clusters
    unique_clusters = unique(idx);

    % Store each cluster separately in the workspace
    cluster_data = struct(); % Create a struct to hold cluster data
    for i = 1:num_clusters
        cluster_data.(sprintf('Cluster_%d', i)) = cut_pc(idx == i, :);
    end

    % Assign clusters to the workspace
    assignin('base', 'cluster_data', cluster_data);
    disp('Clusters stored in workspace as struct "cluster_data". Access each cluster as cluster_data.Cluster_X');

    % Visualization: Plot all clusters with mean points
    figure;
    hold on;
    grid on;
    box on;
    colors = lines(num_clusters); % Use distinct colors for each cluster

    % Scatter plot of all clusters
    for i = 1:num_clusters
        cluster_points = cut_pc(idx == i, :);
        scatter3(cluster_points(:,1), cluster_points(:,2), cluster_points(:,3), 10, colors(i,:), 'filled');
    end

    % Plot centroids with larger markers
    scatter3(C(:,1), C(:,2), C(:,3), 100, 'k', 'filled', 'd'); % Centroids in black diamonds

    % Labels and formatting
    title('Point Cloud Clustering with K-Means', 'Interpreter', 'latex', 'FontSize', 14);
    xlabel('$X$', 'Interpreter', 'latex', 'FontSize', 12);
    ylabel('$Y$', 'Interpreter', 'latex', 'FontSize', 12);
    zlabel('$Z$', 'Interpreter', 'latex', 'FontSize', 12);
    axis equal;
    legend(arrayfun(@(x) sprintf('Cluster %d', x), 1:num_clusters, 'UniformOutput', false), 'Location', 'best');
    hold off; grid on; view(3);
end


% Generate rough surface
function pointcloud = read_pointcloud(file_name)
    if endsWith(file_name, '.txt')
        pointcloud = readmatrix(file_name);
    elseif endsWith(file_name, '.mat')
        data = load(file_name);
        pointcloud = data.vertices;
    else
        error('Unsupported file format. Use .txt or .mat.');
    end

    % Check if the loaded data is valid
    if size(pointcloud, 2) ~= 3
        error('Invalid point cloud format. Expected an nx3 matrix.');
    end

    fprintf('Loaded point cloud from %s (%d points)\n', file_name, size(pointcloud, 1));
end

function [idx,res,u,v,val] = bsfit(x,n,u,v,varargin)
%         'tol'       Convergence tolerance during NLS iterations
%         'iter'      Maximum number of Newton-Raphson iterations
%         'coef'      Relaxation coefficients of knot permutation
%         'bico'      Binomial coefficient vector of degree 'N+1'
%         'nlls'      No-input-data query for NLLS fitting method
%         'plot'      Create plot with iteration convergence logs

    % Get surface size and order
    m = size(x,1);
    if nargin<2 || isempty(n)
        n = 4;
    end
    
    % Get pairs of parameter-values
    if nargin>4
        flag = true;
        [varargin{:}] = convertStringsToChars(varargin{:});
    else
        flag = false;
    end
    
    % Set optional parameters
    arg = {'tol','iter','coef','bico','nlls','plot'};
    def = {min(1e-4,sum(range(x))/(6*m)), 2, 0.5,0,0,0};
    [tol,imax,rlx,b,~,fig] = internal.stats.parseArgs(arg,def,varargin{:});
    
    % Initialise U knots
    if nargin<3 || isempty(u)
        u = x(:,1);
        u = u-min(u);
        u = u/max(u);
    else
        u = double(u(:));
        u = u-min(u);
        u = u/max(u);
    end
    
    % Initialise V knots
    if nargin<4 || isempty(v)
        v = x(:,2);
        v = v-min(v);
        v = v/max(v);
    else
        v = double(v(:));
        v = v-min(v);
        v = v/max(v);
    end
    
    % Initialise parameters
    p = n+1;
    q = p:-1:1;
    r = 0:n;
    s = n-r;
    
    % Initialise binomial coefficients
    if b==0
        b = bctp(p);
    else
        b = reshape(b.*b',1,[]);
    end
    
    % Initialise basis functions
    y = 1-u;
    z = 1-v;
    c(:,p) = 0*u+1;
    d = c;
    e = c;
    f = d;
    
    % Create basis functions
    for i = n:-1:1
        c(:,i) = c(:,i+1).*u;
        d(:,i) = d(:,i+1).*v;
        e(:,i) = e(:,i+1).*y;
        f(:,i) = f(:,i+1).*z;
    end
    
    % Assemble Bernstein matrix
    a = b.*reshape(repmat(c(:,q).*e,p,1),m,[]).*repmat(d(:,q).*f,1,p);
    
    % Solve linear system
    idx = a'*a\(a'*x);
    res = a*idx-x;
    
    % Exit criterion for LLS case
    if ~flag
        if nargout>1
            res = sum(sqrt(sum(res.*res,2)))/m;
            if nargout>4
                val = a*idx;
            end
        end
        return
    end
    
    % Initialise convergence parameters
    t = 0;
    iter = 0;
    if fig~=0
        sse = zeros(imax+1,1);
        sse(1) = sum(res.*res,'all');
    end
    
    % Newton-Raphson iterations
    while norm(t-res)/max(1,norm(res))>tol
        
        % Initialise basis functions
        g = c*0;
        g(:,2) = 1;
        h = g;
        j = g;
        k = g;
        
        % Create basis functions
        for i = 3:p
            g(:,i) = g(:,i-1).*u;
            h(:,i) = h(:,i-1).*v;
            j(:,i) = j(:,i-1).*y;
            k(:,i) = k(:,i-1).*z;
        end
        
        % Calculate U-derivative
        du = b.*reshape(repmat(r.*g.*e-c(:,q).*s.*j(:,q),p,1),m,[]).*...
             repmat(d(:,q).*f,1,p)*idx;
        
        % Calculate V-derivative
        dv = b.*reshape(repmat(c(:,q).*e,p,1),m,[]).*repmat(r.*h.*f-...
             s.*d(:,q).*k(:,q),1,p)*idx;
        
        % Produce U-permutation
        u = u-rlx*sum(du.*res,2)./sum(du.*du,2);
        u = u-min(u);
        u = u/max(u);
        
        % Produce V-permutation
        v = v-rlx*sum(dv.*res,2)./sum(dv.*dv,2);
        v = v-min(v);
        v = v/max(v);
        
        % Initialise basis functions
        y = 1-u;
        z = 1-v;
        c(:,p) = 0*u+1;
        d = c;
        e = c;
        f = d;
        
        % Create basis functions
        for i = n:-1:1
            c(:,i) = c(:,i+1).*u;
            d(:,i) = d(:,i+1).*v;
            e(:,i) = e(:,i+1).*y;
            f(:,i) = f(:,i+1).*z;
        end
        
        % Assemble Bernstein matrix
        a = b.*reshape(repmat(c(:,q).*e,p,1),m,[]).*repmat(d(:,q).*f,1,p);
        
        % Solve linear system
        idx = a'*a\(a'*x);
        t = res;
        res = a*idx-x;
        
        % Track convergence logs
        if fig~=0
            sse(iter+1) = sum(res.*res,'all');
        end
        
        % Exit criterion
        iter = iter+1;
        if iter==imax
            break
        end
    end
    
    % Prepare outputs
    if nargout>1
        res = sum(sqrt(sum(res.*res,2)))/m;
        if nargout>4
            val = a*idx;
        end
    end
    
    % % Generate residual plot
    % if fig~=0
    %     figure(10);
    %     semilogy(sse(sse>0), 'LineWidth', 1.5, 'Color', 'b'); % Log scale for better visualization
    %     xlabel('Iteration Number', 'Interpreter', 'latex', 'FontSize', 12);
    %     ylabel('Sum of Squared Error (SSE)', 'Interpreter', 'latex', 'FontSize', 12);
    %     title('NLLS Convergence Log', 'Interpreter', 'latex', 'FontSize', 14);
    %     grid on;
    %     box on;
    %     set(gca, 'FontSize', 12, 'LineWidth', 1.2, 'XColor', 'k', 'YColor', 'k', ...
    %     'YScale', 'log'); % Log scale on the Y-axis for better convergence visualization
    %     xlim([1 length(sse(sse>0))]);
    %     ylim([min(sse(sse>0))*0.9, max(sse(sse>0))*1.1]);
    % end
end

% Binomial coefficient tensor product
function b = bctp(n)
    % Iterative sums
    if n<30
        b(n,n) = 1;
        for i = 1:n
            j = i-1;
            b(i) = 1;
            b(i,i) = 1;
            for k = 2:j
                b(i,k) = b(j,k-1)+b(j,k);
            end
        end
        b = b(n,:);
        
    % Symmetric products
    else
        m = n-1;
        b(n) = 1;
        b(m) = m;
        for i = 3:ceil(0.5*n)
            k = m;
            for j = 2:i-1
                k = k*(n-j)/j;
            end
            b(n-j) = k;
        end
        b(1:i) = b(n:-1:n-j);
    end
    
    % Linear form
    b = reshape(b.*b',1,[]);
end

function [x,y,z] = bsval(x,u,v,b)
    % Initialise dimensions
    m = size(x,1);
    n = sqrt(m);
    
    % Parse knot vectors
    if nargin < 3 || isempty(u) || isempty(v)
        [u,v] = meshgrid(0:1/99:1, 0:1/99:1);
        u = u(:);
        v = v(:);
        p = 1e4;
    else
        u = double(u(:));
        v = double(v(:));
        p = length(u);
        
        % Correct outlying values
        if any(u<0) || any(u>1)
            u = u-min(u);
            u = u/max(u); 
        end
        if any(v<0) || any(v>1)
            v = v-min(v);
            v = v/max(v); 
        end
    end
    
    % Parse binomial coefficient
    if nargin<4 || isempty(b)
        b = bctp(n);
    else
        b = reshape(b.*b',1,[]);
    end
    
    % Prepare basis functions
    uu = 1-u;
    vv = 1-v;
    u1(:,n) = 0*u+1;
    v1 = u1;
    u2 = u1;
    v2 = u1;
    
    % Create basis functions
    for i = n-1:-1:1
        u1(:,i) = u1(:,i+1).*u;
        v1(:,i) = v1(:,i+1).*v;
        u2(:,i) = u2(:,i+1).*uu;
        v2(:,i) = v2(:,i+1).*vv;
    end
    
    % Assemble Bernstein matrix
    x = b.*reshape(repmat(u1(:,n:-1:1).*u2,n,1),p,m).*...
        repmat(v1(:,n:-1:1).*v2,1,n)*x;
    
    % Format outputs
    if nargout>1
        n = sqrt(length(u));
        if n==fix(n)
            z = reshape(x(:,3),n,n);
            y = reshape(x(:,2),n,n);
            x = reshape(x(:,1),n,n);
        else
            z = x(:,3);
            y = x(:,2);
            x = x(:,1);
        end
    end
end

