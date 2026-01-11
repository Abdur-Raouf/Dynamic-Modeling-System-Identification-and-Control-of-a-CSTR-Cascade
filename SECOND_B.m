clear; clc; close all;

%% Process parameters (same as your identification code)
V        = 2.1;      % reactor volume
F        = 0.085;    % flow rate
k        = 0.040;    % reaction rate constant
CA0_nom  = 0.925;    % nominal inlet concentration
Ts       = 1;        % sampling time (min)

%% Steady-state calculations (no step in CA0)
FV  = F / V;
FVk = FV + k;

CA1_ss = (FV * CA0_nom) / FVk;     % steady-state CA1
CA2_ss = (FV * CA1_ss)  / FVk;     % steady-state CA2 (this is our CV at SS)

fprintf('Steady-state values:\n');
fprintf('  CA1_ss = %.6f\n', CA1_ss);
fprintf('  CA2_ss = %.6f\n\n', CA2_ss);

K_single = FV / FVk;
tau_single = 1 / FVk;

Kp     = K_single^2;      % overall DC gain from CA0 to CA2
Tau_P  = 2 * tau_single;  % equivalent time constant
Tau_D  = 0;               % assume no dead time


Tau_cl = Tau_P / 2;

% Direct Synthesis controller settings
% For Gp(s) = Kp / (Tau_P s + 1), desired Gcl(s) = 1/(Tau_cl s + 1),
% Gc(s) = (Tau_P s + 1)/(Kp (Tau_cl + Tau_D) s)
% => PI form: Kc (1 + 1/(Tau_I s)) with:
%Kc    = (1 / Kp) * (Tau_P / (Tau_cl + Tau_D));
Kc = 50;
Tau_I = Tau_P;    % integral time

fprintf('DIRECT SYNTHESIS CONTROLLER (based on CA2 model):\n');
fprintf('  Process model:     G2(s) ≈ %.6f / (%.6f s + 1)\n', Kp, Tau_P);
fprintf('  Desired Tau_cl:    %.6f\n', Tau_cl);
fprintf('  P/PI settings:\n');
fprintf('    Kc   = %.6f\n', Kc);
fprintf('    TauI = %.6f\n\n', Tau_I);

%% Closed-loop simulation settings
N  = 3000;                % number of samples
t  = (0:N-1)' * Ts;       % time vector

% Setpoint profile for CA2 (servo problem)
r = CA2_ss * ones(N,1);
r(501:end) = 1.05 * CA2_ss;   % +5% SP step at k = 500

% Disturbance profile on CA0 (regulatory problem)
% Disturbance is added to CA0 (in addition to MV effect).
d = zeros(N,1);
d(2001:end) = 0.05 * CA0_nom; % +5% disturbance at k = 2000

% Initial states: system at steady state
xP  = zeros(2,N);   % states [CA1; CA2] for P controller
xPI = zeros(2,N);   % states [CA1; CA2] for PI controller

xP(:,1)  = [CA1_ss; CA2_ss];
xPI(:,1) = [CA1_ss; CA2_ss];

% Control signals (change in CA0 from nominal)
uP  = zeros(N,1);
uPI = zeros(N,1);

% PI integral state
I_PI = 0;

%% Closed-loop simulation: P and PI controllers in parallel

for k_step = 1:N-1
    
    %% ---- P controller branch ----
    yP = xP(2,k_step);             % CA2 as measured output
    eP = r(k_step) - yP;           % control error
    uP(k_step) = Kc * eP;          % P control law
    
    %% ---- PI controller branch ----
    yPI = xPI(2,k_step);           % CA2 as measured output
    ePI = r(k_step) - yPI;
    I_PI = I_PI + (Ts / Tau_I) * ePI;  % discrete integral
    uPI(k_step) = Kc * (ePI + I_PI);   % PI control law
    
    %% ---- Plant input (actual CA0) including disturbance ----
    CA0_P  = CA0_nom + uP(k_step)  + d(k_step);
    CA0_PI = CA0_nom + uPI(k_step) + d(k_step);
    
    %% ---- Nonlinear plant propagation over one sampling interval ----
    t_span = [t(k_step) t(k_step+1)];
    
    % P controller plant
    [~, x_trajP] = ode45(@(tt,xx) cstr_cascade_ode(tt, xx, CA0_P, F, V, k), ...
                         t_span, xP(:,k_step));
    xP(:,k_step+1) = x_trajP(end,:)';
    
    % PI controller plant
    [~, x_trajPI] = ode45(@(tt,xx) cstr_cascade_ode(tt, xx, CA0_PI, F, V, k), ...
                          t_span, xPI(:,k_step));
    xPI(:,k_step+1) = x_trajPI(end,:)';
    
end

% Hold final control value at last sample
uP(N)  = uP(N-1);
uPI(N) = uPI(N-1);

% Extract CA2 trajectories
yP  = xP(2,:)';      % CA2 with P controller
yPI = xPI(2,:)';     % CA2 with PI controller

%% Plot results: like your sir's 3-subplot structure, but for both P & PI

figure(1); clf; set(gcf,'Name','Closed-loop Control of CA2','NumberTitle','off');

% (1) P controller: CA2 vs setpoint
subplot(2,2,1);
plot(t, r, 'k--', 'LineWidth', 1.0); hold on;
plot(t, yP, 'LineWidth', 1.4);
xlabel('Time (min)');
ylabel('CA_2');
title('P Controller: CA_2 vs Setpoint');
legend('Setpoint','CA_2 (P)','Location','Best');
grid on;
xline(500,  '--r', '500',  'LabelVerticalAlignment','bottom');   % SP step
xline(2000, '--m', '2000', 'LabelVerticalAlignment','bottom');   % disturbance

% (2) PI controller: CA2 vs setpoint
subplot(2,2,2);
plot(t, r, 'k--', 'LineWidth', 1.0); hold on;
plot(t, yPI, 'LineWidth', 1.4);
xlabel('Time (min)');
ylabel('CA_2');
title('PI Controller: CA_2 vs Setpoint    ');
legend('Setpoint','CA_2 (PI)','Location','Best');
grid on;
xline(500,  '--r', '500',  'LabelVerticalAlignment','bottom');
xline(2000, '--m', '2000', 'LabelVerticalAlignment','bottom');

% (3) P controller MV (change in CA0)
subplot(2,2,3);
plot(t, uP, 'LineWidth', 1.2);
xlabel('Time (min)');
ylabel('\Delta CA_0 (P)');
title('P Controller Output (MV)');
grid on;

% (4) PI controller MV (change in CA0)
subplot(2,2,4);
plot(t, uPI, 'LineWidth', 1.2);
xlabel('Time (min)');
ylabel('\Delta CA_0 (PI)');
title('PI Controller Output (MV)');
grid on;

%% --- Nonlinear 2-CSTR model used above ---
function dxdt = cstr_cascade_ode(~, x, CA0, F, V, k)
    % x(1) = CA1, x(2) = CA2
    CA1 = x(1);
    CA2 = x(2);
    
    dCA1dt = (F/V) * (CA0 - CA1) - k * CA1;
    dCA2dt = (F/V) * (CA1 - CA2) - k * CA2;
    
    dxdt = [dCA1dt; dCA2dt];
end
