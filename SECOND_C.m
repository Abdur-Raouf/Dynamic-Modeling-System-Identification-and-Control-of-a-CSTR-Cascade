%% First-order root locus (zoomed -1 to 1 on real axis)
clear; clc; close all;

% --- plant numeric values ---
K_single = 85/169;                
tau_single = 2100/169;             

Kp = K_single^2;                   
Tau_P = 2 * tau_single;           

s = tf('s');
Gp = Kp / (Tau_P*s + 1)          

% --- Kc samples ---
Kc_samples = [-15, -8, -3.95, 0, 7.1,20,30,40];

% --- compute s(Kc) continuous ---
Kc_range = linspace(-5,10,600);
s_vals = -(1 + Kc_range .* Kp) / Tau_P;   

% critical Kc
Kc_crit = -1 / Kp;

%% Figure
figure('Color','w','Units','normalized','Position',[0.12 0.12 0.6 0.6]); hold on;

% plot s(Kc) curve (horizontal line)
plot(s_vals, zeros(size(s_vals)), '-', 'LineWidth', 2, 'Color',[0 0.45 0.74]);

% mark sample poles
for K = Kc_samples
    pole_s = -(1 + K * Kp) / Tau_P;
    plot(pole_s, 0, 'ks', 'MarkerSize',8, 'MarkerFaceColor','y');
    text(pole_s, 0.15, sprintf('Kc=%.2g',K), 'HorizontalAlignment','center');
end

% draw axes through origin
plot([-1 1],[0 0],'k-','LineWidth',1.4); 
plot([0 0],[-5 5],'k-','LineWidth',1.4); 

% ---- ZOOMED RANGE ----
xlim([-0.5 0.1]);      % <--- Zoomed
ylim([-5 5]);

% ticks you want
xticks(-1:0.01:1);
yticks(-4:1:4);

% grid and labels
grid on;
xlabel('Real part (s)');
ylabel('Imag part (s)');
title('Root locus (first-order model)  in Real(s)');

% show critical Kc text
text(-0.95, 4.5, sprintf('Kc_{crit} = %.4f', Kc_crit));

%% Sample printout
fprintf('\nSample Pole Values:\n');
for K = Kc_samples
    p = -(1 + K * Kp) / Tau_P;
    fprintf('  Kc = %6.3f   ->  s = %12.6f\n', K, p);
end
disp(' ')
disp('Above Critical point Kc = "-3.95", s (poles) position shifted to right half plane which makes unstable')