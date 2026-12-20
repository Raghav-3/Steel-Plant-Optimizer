from pydantic import BaseModel, Field


class StageConfig(BaseModel):
    mean_duration: float
    std_duration: float


class SMSConfig(BaseModel):
    min_process_time: float = Field(default=5.0, ge=0.0)
    k_thermal: float = Field(default=0.5, ge=0.0, description="Thermal loss rate in deg C / min")
    n_bof: int = Field(default=2, ge=1)
    n_lrf: int = Field(default=2, ge=1)
    n_vd: int = Field(default=1, ge=1)
    n_ccm: int = Field(default=2, ge=1)
    bof: StageConfig = Field(default_factory=lambda: StageConfig(mean_duration=40.0, std_duration=5.0))
    lrf: StageConfig = Field(default_factory=lambda: StageConfig(mean_duration=45.0, std_duration=6.0))
    vd: StageConfig = Field(default_factory=lambda: StageConfig(mean_duration=35.0, std_duration=4.0))
    ccm: StageConfig = Field(default_factory=lambda: StageConfig(mean_duration=50.0, std_duration=7.0))

