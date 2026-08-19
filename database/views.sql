CREATE OR REPLACE VIEW vw_daily_kpi AS

SELECT

    report_date,

    COUNT(DISTINCT well_id) AS active_wells,

    SUM(oil_bpd) AS total_oil,

    SUM(gas_mscfd) AS total_gas,

    SUM(water_bpd) AS total_water,

    AVG(flow_time) AS avg_flow_time

FROM production_daily

GROUP BY report_date;

CREATE OR REPLACE VIEW vw_monthly_kpi AS

SELECT

    DATE_TRUNC('month', report_date) AS month,

    SUM(oil_bpd) total_oil,

    SUM(gas_mscfd) total_gas,

    SUM(water_bpd) total_water

FROM production_daily

GROUP BY 1;