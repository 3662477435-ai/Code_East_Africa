from __future__ import annotations

import model1_spatial_constraints
import model2_temporal_trends
import model3_temporal_anomalies


def main() -> None:
    model1_spatial_constraints.main()
    model2_temporal_trends.main()
    model3_temporal_anomalies.main()


if __name__ == "__main__":
    main()
