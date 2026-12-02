from dataclasses import FrozenInstanceError

import astropy.units as u
import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM, Planck18
from astropy.tests.helper import assert_quantity_allclose

from pyc2ray.cosmology import Cosmology21cm

COSMO_KW = {
    "H0": Planck18.H0,
    "Om0": Planck18.Om0,
    "Ob0": Planck18.Ob0,
    "Tcmb0": Planck18.Tcmb0,
    "Neff": Planck18.Neff,
    "m_nu": Planck18.m_nu,
}
ABU = {"abu_h": 0.926, "abu_he": 0.074, "abu_he_mass": 0.2486}


@pytest.fixture
def cosmo() -> Cosmology21cm:
    return Cosmology21cm(
        **COSMO_KW,
        **ABU,
        name="Cosmology21cm",
    )


def test_class_constants() -> None:
    assert_quantity_allclose(Cosmology21cm.nu0, 1420.405751768 * u.MHz)
    assert_quantity_allclose(Cosmology21cm.lambda0, 21.106 * u.cm, rtol=1e-4)
    assert_quantity_allclose(Cosmology21cm.A10, 2.85e-15 / u.s)


def test_init(cosmo: Cosmology21cm) -> None:
    assert isinstance(cosmo, FlatLambdaCDM)
    assert_quantity_allclose(cosmo.H0, Planck18.H0)
    assert cosmo.Om0 == pytest.approx(Planck18.Om0)
    assert cosmo.Ob0 == pytest.approx(Planck18.Ob0)

    assert cosmo.abu_h == ABU["abu_h"]
    assert cosmo.abu_he == ABU["abu_he"]
    assert cosmo.abu_he_mass == ABU["abu_he_mass"]
    assert cosmo.abu_h_mass == pytest.approx(1.0 - ABU["abu_he_mass"])
    assert cosmo.mean_molecular == pytest.approx(ABU["abu_h"] + 4.0 * ABU["abu_he"])
    assert cosmo.fHc == pytest.approx(
        (1.0 - ABU["abu_he_mass"]) * COSMO_KW["Ob0"] / COSMO_KW["Om0"]
    )


def test_defaults() -> None:
    cosmo = Cosmology21cm(**COSMO_KW)
    assert cosmo.abu_h == pytest.approx(0.926)
    assert cosmo.abu_he == pytest.approx(0.074)
    assert cosmo.abu_he_mass == pytest.approx(0.2486)


@pytest.mark.parametrize("name", ABU)
def test_abundances_are_parameters(cosmo: Cosmology21cm, name: str) -> None:
    assert name in Cosmology21cm.parameters
    assert name in cosmo.parameters
    assert cosmo.parameters[name] == getattr(cosmo, name)
    assert name in repr(cosmo)


def test_class_constants_are_not_parameters(cosmo: Cosmology21cm) -> None:
    for name in ("nu0", "lambda0", "A10"):
        assert name not in cosmo.parameters
    with pytest.raises(TypeError):
        Cosmology21cm(**COSMO_KW, nu0=1.0 * u.Hz)


@pytest.mark.parametrize("name", ABU)
def test_frozen(cosmo: Cosmology21cm, name: str) -> None:
    with pytest.raises(FrozenInstanceError):
        setattr(cosmo, name, 0.5)


def test_clone_keeps_abundances(cosmo: Cosmology21cm) -> None:
    other = cosmo.clone(Om0=0.3)
    assert isinstance(other, Cosmology21cm)
    assert other.Om0 == pytest.approx(0.3)
    for name in ABU:
        assert getattr(other, name) == getattr(cosmo, name)


def test_clone_updates_derived(cosmo: Cosmology21cm) -> None:
    other = cosmo.clone(abu_he_mass=0.25)
    assert other.abu_he_mass == pytest.approx(0.25)
    assert other.abu_h_mass == pytest.approx(0.75)
    assert other.fHc == pytest.approx(0.75 * other.Ob0 / other.Om0)
    assert other.nH != cosmo.nH


def test_equality(cosmo: Cosmology21cm) -> None:
    same = Cosmology21cm(
        **COSMO_KW,
        **ABU,
        name="Cosmology21cm",
    )
    assert cosmo == same
    assert cosmo != cosmo.clone(abu_he=0.07)
    assert cosmo != FlatLambdaCDM(**COSMO_KW)


@pytest.mark.parametrize(("name", "value"), ABU.items())
def test_validator_out_of_range(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        Cosmology21cm(**COSMO_KW, **{name: 100 * value})


@pytest.mark.parametrize(("name", "value"), ABU.items())
def test_validator_casts_to_float(name: str, value: float) -> None:
    cosmo = Cosmology21cm(**COSMO_KW, **{name: value * u.one})
    assert isinstance(getattr(cosmo, name), float)


def test_validator_abundance_sum() -> None:
    with pytest.raises(ValueError, match="abu_h \\+ abu_he"):
        Cosmology21cm(**COSMO_KW, abu_h=0.95, abu_he=0.1)


def test_validator_abundance_sum_on_clone(cosmo: Cosmology21cm) -> None:
    with pytest.raises(ValueError, match="abu_h \\+ abu_he"):
        cosmo.clone(abu_he=0.1)


def test_nH(cosmo: Cosmology21cm) -> None:
    expected = 1.547999698377008e-7 * u.cm**-3
    assert_quantity_allclose(cosmo.nH, expected)


@pytest.mark.parametrize("z", [0.0, 6.0, 9.0, 20.0])
def test_mean_nH(cosmo: Cosmology21cm, z: float) -> None:
    assert_quantity_allclose(cosmo.mean_nH(z), cosmo.nH * (1 + z) ** 3)


@pytest.mark.parametrize("z", [0.0, 6.0, 8.0, 9.0, 10.0])
def test_z2nu(cosmo: Cosmology21cm, z: float) -> None:
    expected = 1420.405751768 * u.MHz / (1 + z)
    assert_quantity_allclose(cosmo.z2nu(z), expected)


def test_Tstar(cosmo: Cosmology21cm) -> None:
    expected = 68.168 * u.mK
    assert_quantity_allclose(cosmo.Tstar, expected, rtol=1e-4)


def test_meanT(cosmo: Cosmology21cm) -> None:
    expected = 3.8482714451321964 * u.mK
    assert_quantity_allclose(cosmo.meanT, expected)


@pytest.mark.parametrize("z", [7.0, 9.0, 12.0])
def test_dTb_mean_neutral(cosmo: Cosmology21cm, z: float) -> None:
    expected = cosmo.meanT * (1 + z) ** 2 / cosmo.efunc(z)
    assert_quantity_allclose(cosmo.dTb(z), expected)


def test_dTb_ionized_fraction(cosmo: Cosmology21cm) -> None:
    z = 8.0
    dT0 = cosmo.dTb(z)
    assert_quantity_allclose(cosmo.dTb(z, xHII=np.array([1.0])), 0.0 * u.K)
    assert_quantity_allclose(cosmo.dTb(z, xHII=np.array([0.5])), 0.5 * dT0)


def test_dTb_array(cosmo: Cosmology21cm) -> None:
    z = 8.0
    rng = np.random.default_rng(42)
    ndens = rng.uniform(0.5, 1.5, size=(4, 4, 4)) * cosmo.mean_nH(z)
    xHII = rng.uniform(0.0, 1.0, size=ndens.shape)

    dT = cosmo.dTb(z, ndens=ndens, xHII=xHII)
    assert dT.shape == ndens.shape
    expected = cosmo.dTb(z) * (1 - xHII) * ndens / ndens.mean()
    assert_quantity_allclose(dT, expected)


def test_dTb_xHII_without_ndens(cosmo: Cosmology21cm) -> None:
    z = 8.0
    xHII = np.random.default_rng(0).uniform(0.0, 1.0, size=(3, 4))
    dT = cosmo.dTb(z, xHII=xHII)
    assert dT.shape == xHII.shape
    assert_quantity_allclose(dT, cosmo.dTb(z) * (1 - xHII))


def test_dTb_ndens_plain_array(cosmo: Cosmology21cm) -> None:
    z = 8.0
    ndens = np.array([1.0, 2.0, 3.0]) * cosmo.mean_nH(z)
    assert_quantity_allclose(cosmo.dTb(z, ndens=ndens.value), cosmo.dTb(z, ndens=ndens))


def test_dTb_spin_temperature(cosmo: Cosmology21cm) -> None:
    z = 8.0
    Tcmb = cosmo.Tcmb(z)
    dT0 = cosmo.dTb(z)
    assert_quantity_allclose(cosmo.dTb(z, Ts=Tcmb), 0.0 * u.K, atol=1e-10 * u.K)
    assert_quantity_allclose(cosmo.dTb(z, Ts=2 * Tcmb), 0.5 * dT0)
    assert_quantity_allclose(cosmo.dTb(z, Ts=0.5 * Tcmb), -dT0)
    # plain float is interpreted as K
    assert_quantity_allclose(cosmo.dTb(z, Ts=2 * Tcmb.value), 0.5 * dT0)


@pytest.mark.parametrize("Ts", [50.0, 50.0 * u.K, np.array([50.0]) * u.K])
def test_dTb_spin_temperature_scalar_shapes(
    cosmo: Cosmology21cm, Ts: u.Quantity
) -> None:
    z = 8.0
    expected = cosmo.dTb(z) * (1 - cosmo.Tcmb(z) / (50.0 * u.K))
    assert_quantity_allclose(cosmo.dTb(z, Ts=Ts), expected)


@pytest.mark.parametrize(
    "Ts", [np.array([50.0, 60.0]) * u.K, np.full((1, 1), 50.0) * u.K]
)
def test_dTb_spin_temperature_bad_shape(cosmo: Cosmology21cm, Ts: u.Quantity) -> None:
    with pytest.raises(ValueError, match="Ts must be a scalar"):
        cosmo.dTb(8.0, Ts=Ts)


def test_dTb_helium_not_implemented(cosmo: Cosmology21cm) -> None:
    with pytest.raises(NotImplementedError):
        cosmo.dTb(8.0, flag_he=True)
