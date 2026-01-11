clearvars; close all; clc;

%% ---------------- Parameters --------------------
V = 2.1;
F = 0.085;
k = 0.040;
CA0_nom = 0.925;

Ts = 1;
t_final = 400;
tspan = 0:Ts:t_final;

FV = F / V;

x0 = [0.236; 0.05];

step_time = 100;
CA0_inc = CA0_nom * 1.10;
CA0_dec = CA0_nom * 0.90;

noise_std_frac = 0.01;

Lo_Bound = [0, 0];
Up_Bound = [1000, 1000];
x_initial_guess = [0.5, 50];
options = optimset('Display','off','TolX',1e-9,'TolFun',1e-9,'MaxIter',2000);

%% ---------------- Analytic values ----------------
CA1_ss = (FV*CA0_nom)/(FV + k);
CA2_ss = (FV*CA1_ss)/(FV + k);

Kp1_analytic = (FV)/(FV + k);
tau1_analytic = 1/(FV + k);

Kp2_analytic = (FV/(FV + k))^2;
tau2_equiv = 2/(FV + k);

%% ---------------- ODE model ----------------------
odefun = @(t,x,CA0) [(F/V)*(CA0 - x(1)) - k*x(1);
                     (F/V)*(x(1) - x(2)) - k*x(2)];

run_ode = @(CA0f) deval(ode45(@(t,x) odefun(t,x,CA0f(t)), tspan, x0), tspan)';

%% ---------------- Clean + Noisy data -------------
CA0_profile_inc = @(t) (t < step_time).*CA0_nom + (t >= step_time).*CA0_inc;
CA0_profile_dec = @(t) (t < step_time).*CA0_nom + (t >= step_time).*CA0_dec;

sim_inc_clean = run_ode(CA0_profile_inc);
sim_dec_clean = run_ode(CA0_profile_dec);

rng(0)
noise_inc = noise_std_frac * [CA1_ss, CA2_ss] .* randn(size(sim_inc_clean));
noise_dec = noise_std_frac * [CA1_ss, CA2_ss] .* randn(size(sim_dec_clean));

sim_inc_noisy = sim_inc_clean + noise_inc;
sim_dec_noisy = sim_dec_clean + noise_dec;

%% ---------------- Identification -----------------
fit_step = @(t,y,t0,du,y0,xg) ...
    fit_with_fmincon(t,y,t0,du,y0,xg,Lo_Bound,Up_Bound,options);

idx_after = find(tspan >= step_time,1);
t_fit = tspan(idx_after:end)';

du_inc = CA0_inc - CA0_nom;
du_dec = CA0_dec - CA0_nom;

%% CA1 clean inc
y = sim_inc_clean(:,1);
[x_CA1_inc,~] = fit_step(t_fit, y(idx_after:end), step_time, du_inc, y(idx_after), x_initial_guess);

%% CA1 clean dec
y = sim_dec_clean(:,1);
[x_CA1_dec,~] = fit_step(t_fit, y(idx_after:end), step_time, du_dec, y(idx_after), x_initial_guess);

%% CA2 clean inc
y = sim_inc_clean(:,2);
[x_CA2_inc,~] = fit_step(t_fit, y(idx_after:end), step_time, du_inc, y(idx_after), x_initial_guess);

%% CA2 clean dec
y = sim_dec_clean(:,2);
[x_CA2_dec,~] = fit_step(t_fit, y(idx_after:end), step_time, du_dec, y(idx_after), x_initial_guess);

%% Average CLEAN estimates
Kp1_clean = mean([x_CA1_inc(1), x_CA1_dec(1)]);
tau1_clean = mean([x_CA1_inc(2), x_CA1_dec(2)]);
Kp2_clean = mean([x_CA2_inc(1), x_CA2_dec(1)]);
tau2_clean = mean([x_CA2_inc(2), x_CA2_dec(2)]);

%% ---------------- Noisy identification ----------------
[x_CA1_inc_n,~] = fit_step(t_fit, sim_inc_noisy(idx_after:end,1), step_time, du_inc, sim_inc_noisy(idx_after,1), [Kp1_clean, tau1_clean]);
[x_CA1_dec_n,~] = fit_step(t_fit, sim_dec_noisy(idx_after:end,1), step_time, du_dec, sim_dec_noisy(idx_after,1), [Kp1_clean, tau1_clean]);

[x_CA2_inc_n,~] = fit_step(t_fit, sim_inc_noisy(idx_after:end,2), step_time, du_inc, sim_inc_noisy(idx_after,2), [Kp2_clean, tau2_clean]);
[x_CA2_dec_n,~] = fit_step(t_fit, sim_dec_noisy(idx_after:end,2), step_time, du_dec, sim_dec_noisy(idx_after,2), [Kp2_clean, tau2_clean]);

%% Average PREDICTED (noisy)
Kp1_pred = mean([x_CA1_inc_n(1), x_CA1_dec_n(1)]);
tau1_pred = mean([x_CA1_inc_n(2), x_CA1_dec_n(2)]);
Kp2_pred = mean([x_CA2_inc_n(1), x_CA2_dec_n(1)]);
tau2_pred = mean([x_CA2_inc_n(2), x_CA2_dec_n(2)]);

fprintf('\nCA1 (clean-ID): Kp1 = %.6f, tau1 = %.6f min\n', Kp1_clean, tau1_clean);
fprintf('CA2 (clean-ID): Kp2 = %.6f, tau2 = %.6f min\n\n', Kp2_clean, tau2_clean);

fprintf('CA1 (pred-ID):  Kp1 = %.6f, tau1 = %.6f min\n', Kp1_pred, tau1_pred);
fprintf('CA2 (pred-ID):  Kp2 = %.6f, tau2 = %.6f min\n', Kp2_pred, tau2_pred);


%% -------- Helper function -----------
function [x_opt,fval] = fit_with_fmincon(t,y,t0,du,y0,x0_guess,Lo,Up,opts)
    idx = t >= t0;
    t_rel = t(idx) - t0;
    y_meas = y(idx);

    cost = @(x) sum((y_meas - (y0 + x(1)*du*(1 - exp(-t_rel./x(2))))).^2);

    [x_opt,fval] = fmincon(cost,x0_guess,[],[],[],[],Lo,Up,[],opts);
end


t_train = 0:Ts:300; 
Ntrain = length(t_train);

% Build CA0 profile for training: nominal -> +10% -> -10%
CA0_train_profile = @(t) (t < 100).*CA0_nom + (t >= 100 & t < 200).*(1.10*CA0_nom) + (t >= 200).*(0.90*CA0_nom);

% Local run_ode for this time vector (keeps same odefun & x0)
run_ode_train = @(CA0f, tvec) deval(ode45(@(t,x) odefun(t,x,CA0f(t)), tvec, x0), tvec)';

% Simulate clean training responses
sim_train_clean = run_ode_train(CA0_train_profile, t_train);

% Create noisy version (same noise level you used earlier)
rng(0); % reproducible noise
noise_train = noise_std_frac * [CA1_ss, CA2_ss] .* randn(size(sim_train_clean));
sim_train_noisy = sim_train_clean + noise_train;


% baseline steady states
y1_ss = CA1_ss;
y2_ss = CA2_ss;

% step magnitudes for training (+10% then -10% relative to nominal)
du_up  = 1.10*CA0_nom - CA0_nom;  % +0.10*CA0_nom
du_down = 0.90*CA0_nom - 1.10*CA0_nom; % = -0.20*CA0_nom (second step relative to previous)

% helper for piecewise first-order incremental response (vectorized)
response_piecewise = @(Kp,tau,y0,tvec,t_step1,t_step2,du1,du2) ...
    y0 + ...
    (Kp*du1).*(1 - exp(-max(0,(tvec - t_step1))./tau)).*(tvec >= t_step1) + ...
    (Kp*du2).*(1 - exp(-max(0,(tvec - t_step2))./tau)).*(tvec >= t_step2);

% predicted responses (using predicted params from identification)
y_pred_CA1_train = response_piecewise(Kp1_pred,tau1_pred,y1_ss,t_train,100,200,du_up,du_down);
y_pred_CA2_train = response_piecewise(Kp2_pred,tau2_pred,y2_ss,t_train,100,200,du_up,du_down);

% ---------- Plot Training Figure ----------
figure(3); clf; set(gcf,'Name','Figure 3 - Training','NumberTitle','off');

% 1) CA1 clean
subplot(2,2,1)
plot(t_train, sim_train_clean(:,1),'LineWidth',1.5); hold on;
xline(100,'--k','Step +10%'); xline(200,'--k','Step -10%');
xlabel('Time (samples)'); ylabel('CA1'); title('Training - CA1 (clean)');
legend('CA1 (clean)','Location','best'); grid on;

% 2) CA2 clean
subplot(2,2,2)
plot(t_train, sim_train_clean(:,2),'LineWidth',1.5); hold on;
xline(100,'--k'); xline(200,'--k');
xlabel('Time (samples)'); ylabel('CA2'); title('Training - CA2 (clean)');
legend('CA2 (clean)','Location','best'); grid on;

% 3) CA1 noisy (plant + noise) with predicted overlay
subplot(2,2,3)
plot(t_train, sim_train_noisy(:,1),'b','LineWidth',1.2); hold on;
plot(t_train, y_pred_CA1_train,'r--','LineWidth',1.5);
xline(100,'--k'); xline(200,'--k');
xlabel('Time (samples)'); ylabel('CA1'); title('Training - CA1 (noisy) vs Predicted');
legend('CA1 (noisy)','Predicted CA1','Location','best'); grid on;

% 4) CA2 noisy (plant + noise) with predicted overlay
subplot(2,2,4)
plot(t_train, sim_train_noisy(:,2),'b','LineWidth',1.2); hold on;
plot(t_train, y_pred_CA2_train,'r--','LineWidth',1.5);
xline(100,'--k'); xline(200,'--k');
xlabel('Time (samples)'); ylabel('CA2'); title('Training - CA2 (noisy) vs Predicted');
legend('CA2 (noisy)','Predicted CA2','Location','best'); grid on;



CA0_inc20 = CA0_nom * 1.20;
CA0_dec20 = CA0_nom * 0.80;
du20_inc = CA0_inc20-CA0_nom;
du20_dec = CA0_dec20-CA0_nom;
t50 = 0:Ts:50;

% Validation models
step_model = @(Kp,tau,du,t) Kp*du*(1-exp(-t/tau));

%% ---------------- Figure 2 (Validation) - corrected per your request ----------------
% Time vector: first 100 samples steady, 100->199 +20%, 200->299 -20%
t_val = 0:Ts:299;       % 300 samples (0..299)
Nval = length(t_val);

CA0_nom_local = CA0_nom;
CA0_inc20 = CA0_nom_local * 1.20;
CA0_dec20 = CA0_nom_local * 0.80;

t1 = 100;   % step up time (index/time)
t2 = 200;   % step down time

% steady outputs at nominal (use analytic steady-state you computed)
y1_ss = CA1_ss;   % steady CA1 at nominal CA0
y2_ss = CA2_ss;   % steady CA2 at nominal CA0

% step magnitudes (incremental)
du1 = CA0_inc20 - CA0_nom_local;         % change at t = t1
du2 = CA0_dec20 - CA0_inc20;             % change at t = t2 (will be negative)

% helper: compute piecewise analytical response for a first-order system
response_first_order = @(Kp,tau,y0,du1,du2,t) ...
    y0 + (Kp*du1) .* (1 - exp(-max(0,(t - t1))./tau)) .* (t >= t1) ...
       + (Kp*du2) .* (1 - exp(-max(0,(t - t2))./tau)) .* (t >= t2);

% Prepare figure 2
figure(2); clf('reset');
set(gcf,'Name','Figure 2 - Validation','NumberTitle','off');

% 1) Real CA1 (clean parameters) response to the three-phase CA0 profile
subplot(2,2,1)
y_real_CA1 = response_first_order(Kp1_clean,tau1_clean,y1_ss,du1,du2,t_val);
plot(t_val, y_real_CA1, 'LineWidth',1.6); hold on
yline(y1_ss,'--','Nominal steady'); 
xlabel('Time (samples)'); ylabel('CA1'); title('Real CA1 Model (clean Kp1, tau1)');
xlim([0 t_val(end)]); grid on;
legend('Response','Nominal steady','Location','best');

% 2) Real CA2 (clean parameters)
subplot(2,2,2)
y_real_CA2 = response_first_order(Kp2_clean,tau2_clean,y2_ss,du1,du2,t_val);
plot(t_val, y_real_CA2, 'LineWidth',1.6); hold on
yline(y2_ss,'--','Nominal steady'); 
xlabel('Time (samples)'); ylabel('CA2'); title('Real CA2 Model (clean Kp2, tau2)');
xlim([0 t_val(end)]); grid on;
legend('Response','Nominal steady','Location','best');

% 3) Predicted CA1 (from noisy identification)
subplot(2,2,3)
y_pred_CA1 = response_first_order(Kp1_pred,tau1_pred,y1_ss,du1,du2,t_val);
plot(t_val, y_pred_CA1, 'LineWidth',1.6); hold on
plot(t_val, y_real_CA1, '--', 'LineWidth',1.0); % overlay real for comparison
xlabel('Time (samples)'); ylabel('CA1'); title('Predicted CA1 vs Real (overlay)');
xlim([0 t_val(end)]); grid on;
legend('Predicted','Real','Location','best');

% 4) Predicted CA2 (from noisy identification)
subplot(2,2,4)
y_pred_CA2 = response_first_order(Kp2_pred,tau2_pred,y2_ss,du1,du2,t_val);
plot(t_val, y_pred_CA2, 'LineWidth',1.6); hold on
plot(t_val, y_real_CA2, '--', 'LineWidth',1.0); % overlay real for comparison
xlabel('Time (samples)'); ylabel('CA2'); title('Predicted CA2 vs Real (overlay)');
xlim([0 t_val(end)]); grid on;
legend('Predicted','Real','Location','best');


%% ================= PRINT TRANSFER FUNCTIONS =================

disp('');
disp('                 CLEAN IDENTIFIED MODELS');
disp('');
fprintf('CA1 Clean TF: G1(s) = %.6f / (%.6f*s + 1)\n', Kp1_clean, tau1_clean);
fprintf('CA2 Clean TF: G2(s) = %.6f / (%.6f*s + 1)\n\n', Kp2_clean, tau2_clean);

disp('');
disp('               PREDICTED (NOISY) MODELS');
disp('');
fprintf('CA1 Predicted TF: G1_pred(s) = %.6f / (%.6f*s + 1)\n', Kp1_pred, tau1_pred);
fprintf('CA2 Predicted TF: G2_pred(s) = %.6f / (%.6f*s + 1)\n\n', Kp2_pred, tau2_pred);

disp('');
disp('              DIFFERENCE BETWEEN MODELS');
disp('');
fprintf('ΔKp1 = %.6f   |  Δtau1 = %.6f\n', abs(Kp1_clean-Kp1_pred), abs(tau1_clean-tau1_pred));
fprintf('ΔKp2 = %.6f   |  Δtau2 = %.6f\n', abs(Kp2_clean-Kp2_pred), abs(tau2_clean-tau2_pred));





